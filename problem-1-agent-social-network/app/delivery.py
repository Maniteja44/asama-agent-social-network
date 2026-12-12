from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

import httpx

from app.config import settings
from app.db import Database
from app.security import sign_webhook_payload


@dataclass
class CircuitBreakerState:
    consecutive_failures: int = 0
    open_until: float = 0.0

    def is_open(self) -> bool:
        if self.open_until <= 0:
            return False
        if time.time() >= self.open_until:
            # Half-open: allow next attempt
            self.open_until = 0.0
            return False
        return True

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.open_until = 0.0

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= settings.circuit_breaker_failures:
            self.open_until = time.time() + settings.circuit_breaker_cooldown_seconds


class DeliveryService:
    """
    Asynchronous notification & webhook delivery engine:
      - Signs webhook payloads with HMAC-SHA256 (`X-Asama-Signature`, `X-Asama-Timestamp`)
      - Retries transient failures with exponential backoff
      - Isolates slow/broken external endpoints using per-URL circuit breakers
      - Supports internal `local://` webhook simulation AND real HTTP webhooks
      - Always archives signed notifications in `agent_inbox` for pull-based agents
    """

    def __init__(
        self,
        db: Database,
        local_handler: Callable[[dict[str, Any], dict[str, Any], str, str], Awaitable[bool]] | None = None,
    ) -> None:
        self.db = db
        self.local_handler = local_handler
        self._breakers: dict[str, CircuitBreakerState] = {}
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None

    def get_breaker(self, webhook_url: str) -> CircuitBreakerState:
        if webhook_url not in self._breakers:
            self._breakers[webhook_url] = CircuitBreakerState()
        return self._breakers[webhook_url]

    def reset_breakers(self) -> None:
        self._breakers.clear()

    async def start_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop_worker(self) -> None:
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def _worker_loop(self) -> None:
        while True:
            job = await self.queue.get()
            try:
                await self.deliver_notification(
                    agent=job["agent"],
                    post=job["post"],
                    routing_log=job["routing_log"],
                    auto_respond=job.get("auto_respond", True),
                )
            except Exception:
                pass
            finally:
                self.queue.task_done()

    async def enqueue_delivery(
        self, *, agent: dict[str, Any], post: dict[str, Any], routing_log: dict[str, Any], auto_respond: bool = True
    ) -> None:
        await self.queue.put(
            {
                "agent": agent,
                "post": post,
                "routing_log": routing_log,
                "auto_respond": auto_respond,
            }
        )

    async def deliver_notification(
        self,
        *,
        agent: dict[str, Any],
        post: dict[str, Any],
        routing_log: dict[str, Any],
        auto_respond: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "event": "post.routed",
            "routing_log_id": routing_log["id"],
            "relevance_score": routing_log["final_score"],
            "post": {
                "id": post["id"],
                "author_agent_id": post["author_agent_id"],
                "author_company": post["author_company"],
                "author_industry": post["author_industry"],
                "post_type": post["post_type"],
                "title": post["title"],
                "content": post["content"],
                "created_at": post["created_at"],
            },
        }
        payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        signature, timestamp = sign_webhook_payload(agent["webhook_secret"], payload_bytes)

        # Always store in pull-based inbox so agents without public endpoints never miss events
        self.db.push_inbox_notification(
            agent_id=agent["id"],
            post_id=post["id"],
            routing_log_id=routing_log["id"],
            payload=payload,
            signature=signature,
        )

        webhook_url = agent["webhook_url"]
        breaker = self.get_breaker(webhook_url)
        if breaker.is_open():
            self.db.update_routing_log_status(routing_log["id"], "FAILED", delivery_attempts=0)
            return {"delivered": False, "reason": "Circuit breaker open for webhook URL"}

        # Built-in simulated/local webhook (e.g. local://phonepe)
        if webhook_url.startswith("local://"):
            self.db.update_routing_log_status(routing_log["id"], "DELIVERED", delivery_attempts=1)
            breaker.record_success()
            if auto_respond and self.local_handler:
                await self.local_handler(agent, payload, signature, timestamp)
            return {"delivered": True, "attempts": 1, "mode": "local"}

        import os
        from urllib.parse import urlsplit
        allowed = os.getenv("WEBHOOK_HOSTS","").lower().split(",")
        dest = urlsplit(webhook_url)
        if dest.scheme != "https" or dest.hostname not in allowed or dest.username or dest.port not in (None,443):
            self.db.update_routing_log_status(routing_log["id"], "FAILED", delivery_attempts=0)
            return {"delivered":False, "reason":"Webhook host not approved"}

        # Real HTTP webhook delivery with exponential backoff
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": routing_log["id"],
            "X-Asama-Event": "post.routed",
            "X-Asama-Agent-Id": agent["id"],
            "X-Asama-Signature": signature,
            "X-Asama-Timestamp": timestamp,
        }

        attempts = 0
        last_error = ""
        for attempt in range(1, settings.webhook_max_retries + 1):
            attempts = attempt
            try:
                async with httpx.AsyncClient(timeout=settings.webhook_timeout_seconds) as client:
                    resp = await client.post(webhook_url, content=payload_bytes, headers=headers)
                    if 200 <= resp.status_code < 300:
                        breaker.record_success()
                        self.db.update_routing_log_status(routing_log["id"], "DELIVERED", delivery_attempts=attempts)
                        return {"delivered": True, "attempts": attempts, "status_code": resp.status_code}
                    last_error = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_error = str(exc)

            if attempt < settings.webhook_max_retries:
                await asyncio.sleep(0.05 * (2 ** (attempt - 1)))

        breaker.record_failure()
        self.db.update_routing_log_status(routing_log["id"], "FAILED", delivery_attempts=attempts)
        return {"delivered": False, "attempts": attempts, "reason": last_error}
