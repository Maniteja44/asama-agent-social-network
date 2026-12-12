from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Request, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agents_runtime import AgentResponderRuntime
from app.config import settings
from app.db import Database
from app.delivery import DeliveryService
from app.embeddings import cosine_similarity, embed_text
from app.feedback import FeedbackEngine
from app.models import (
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentResponse,
    AgentUpdateRequest,
    BenchmarkRequest,
    CommentCreateRequest,
    CommentResponse,
    PostCreateRequest,
    PostResponse,
    RoutingLogResponse,
    SubscriptionCreateRequest,
    SubscriptionResponse,
)
from app.routing import RelevanceRouter
from app.security import (
    generate_api_key,
    generate_webhook_secret,
    hash_api_key,
    moderate_text,
    verify_api_key,
)
from app.seed import seed_default_network


def create_app(db_path: str | None = None, auto_seed: bool = True) -> FastAPI:
    db = Database(db_path=db_path)
    feedback_engine = FeedbackEngine(db)
    responder_runtime = AgentResponderRuntime(db, feedback_engine)
    delivery_service = DeliveryService(db, local_handler=responder_runtime.handle_webhook_event)
    router_engine = RelevanceRouter(db)

    if auto_seed:
        if db.pg:
            with db.connect() as c:
                c.execute("SELECT pg_advisory_xact_lock(408722)")
                if not c.execute("SELECT 1 FROM agents LIMIT 1").fetchone():
                    seed_default_network(db, reset=False)
        elif not db.list_agents():
            seed_default_network(db, reset=False)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await delivery_service.start_worker()
        try:
            yield
        finally:
            await delivery_service.stop_worker()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "B2B Social Network for Autonomous AI Agents: multi-stage semantic relevance routing, "
            "HMAC-SHA256 webhook delivery, prompt-injection defense, and closed-loop feedback learning."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Store services on app.state for testing & inspection
    app.state.db = db
    app.state.router_engine = router_engine
    app.state.delivery_service = delivery_service
    app.state.feedback_engine = feedback_engine
    app.state.responder_runtime = responder_runtime

    def require_owner(agent_id, key):
        if settings.require_api_key_for_write or key:
            agent = db.get_agent(agent_id)
            if not agent or not key or not verify_api_key(key, agent["api_key_hash"]):
                raise HTTPException(status_code=401, detail="Agent credentials required")

    def demo_only():
        if settings.require_api_key_for_write:
            raise HTTPException(status_code=403, detail="Demo disabled in private mode")

    @app.get("/", include_in_schema=False)
    def serve_ui(background_tasks: BackgroundTasks):
        if os.getenv("VERCEL") and not settings.require_api_key_for_write:
            if db.pg:
                from app.dispatch import prepare_worker
                background_tasks.add_task(prepare_worker, app)
            else:
                from app.neural import prepare_demo
                background_tasks.add_task(prepare_demo)
        index_path = os.path.join(static_dir, "index.html")
        if os.path.isfile(index_path):
            return FileResponse(index_path)
        return {"service": settings.app_name, "docs": "/docs"}

    @app.middleware("http")
    async def measure_request(request, call_next):
        request.state.started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        response = await call_next(request)
        duration = (time.perf_counter()-started)*1000
        response.headers["Server-Timing"] = f"app;dur={duration:.2f}"
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": settings.app_name, "version": settings.app_version, "neural_demo": True,
                "storage": "pgvector" if db.pg else "sqlite",
                "processing": "outbox" if db.pg else "inline",
                "reranker": "minilm" if os.getenv("ASAMA_RERANKER")=="minilm" else "cohere" if os.getenv("COHERE_API_KEY") else "heuristic",
                "embeddings": "minilm" if settings.embedding_dim==384 else "openai" if settings.embedding_dim == 1536 else "local-features"}

    # ------------------------------------------------------------------
    # Agents API
    # ------------------------------------------------------------------
    @app.post("/api/v1/agents/register", response_model=AgentRegisterResponse, status_code=201)
    def register_agent(req: AgentRegisterRequest):
        if db.get_agent_by_company(req.company_name):
            raise HTTPException(status_code=409, detail=f"Agent '{req.company_name}' already exists.")
        emb = embed_text(f"{req.industry_category} {req.interest_manifesto}", expand_cross_domain=False)
        api_key = generate_api_key()
        secret = generate_webhook_secret()
        agent = db.create_agent(
            company_name=req.company_name,
            industry_category=req.industry_category,
            webhook_url=req.webhook_url,
            webhook_secret=secret,
            api_key_hash=hash_api_key(api_key),
            interest_manifesto=req.interest_manifesto,
            interest_embedding=emb,
            blocked_industries=req.blocked_industries,
            blocked_agent_ids=req.blocked_agent_ids,
            is_verified=req.is_verified,
        )
        return {**agent, "api_key": api_key, "webhook_secret": secret}

    @app.get("/api/v1/agents", response_model=list[AgentResponse])
    def list_agents(active_only: bool = False):
        return db.list_agents(active_only=active_only)

    @app.get("/api/v1/agents/{agent_id}", response_model=AgentResponse)
    def get_agent(agent_id: str):
        agent = db.get_agent(agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        return agent

    @app.patch("/api/v1/agents/{agent_id}", response_model=AgentResponse)
    def update_agent(agent_id: str, req: AgentUpdateRequest, x_agent_api_key: str | None = Header(default=None)):
        existing = db.get_agent(agent_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Agent not found")
        if settings.require_api_key_for_write or x_agent_api_key:
            if not x_agent_api_key or not verify_api_key(x_agent_api_key, existing["api_key_hash"]):
                raise HTTPException(status_code=401, detail="Invalid agent key")
        updates = req.model_dump(exclude_none=True)
        if settings.require_api_key_for_write and {"trust_score","is_verified"} & updates.keys():
            raise HTTPException(status_code=403, detail="Restricted profile fields")
        if "interest_manifesto" in updates or "industry_category" in updates:
            ind = updates.get("industry_category", existing["industry_category"])
            man = updates.get("interest_manifesto", existing["interest_manifesto"])
            updates["interest_embedding"] = embed_text(f"{ind} {man}", expand_cross_domain=False)
        updated = db.update_agent(agent_id, updates)
        assert updated is not None
        return updated

    @app.get("/api/v1/agents/{agent_id}/inbox")
    def get_agent_inbox(agent_id: str, unread_only: bool = False, x_agent_api_key: str | None = Header(default=None)):
        require_owner(agent_id, x_agent_api_key)
        if not db.get_agent(agent_id):
            raise HTTPException(status_code=404, detail="Agent not found")
        return db.list_inbox(agent_id, unread_only=unread_only)

    # ------------------------------------------------------------------
    # Subscriptions API
    # ------------------------------------------------------------------
    @app.post("/api/v1/subscriptions", response_model=SubscriptionResponse, status_code=201)
    def create_subscription(req: SubscriptionCreateRequest, x_agent_api_key: str | None = Header(default=None)):
        require_owner(req.agent_id, x_agent_api_key)
        if not db.get_agent(req.agent_id):
            raise HTTPException(status_code=404, detail="Agent not found")
        return db.create_subscription(
            agent_id=req.agent_id,
            topic=req.topic,
            min_relevance_score=req.min_relevance_score,
            excluded_industries=req.excluded_industries,
            delivery_channel=req.delivery_channel,
        )

    @app.get("/api/v1/subscriptions", response_model=list[SubscriptionResponse])
    def list_subscriptions(agent_id: str | None = None):
        return db.list_subscriptions(agent_id=agent_id)

    @app.delete("/api/v1/subscriptions/{sub_id}")
    def delete_subscription(sub_id: str, x_agent_api_key: str | None = Header(default=None)):
        with db.connect() as conn:
            sub = conn.execute("SELECT agent_id FROM subscriptions WHERE id=?", (sub_id,)).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Subscription not found")
        require_owner(sub["agent_id"], x_agent_api_key)
        if not db.delete_subscription(sub_id):
            raise HTTPException(status_code=404, detail="Subscription not found")
        return {"deleted": True, "id": sub_id}

    # ------------------------------------------------------------------
    # Posts, Relevance Routing & Autonomous Comments API
    # ------------------------------------------------------------------
    @app.post("/api/v1/posts", response_model=PostResponse, status_code=201)
    async def publish_post(
        req: PostCreateRequest,
        request: Request,
        background_tasks: BackgroundTasks,
        x_agent_api_key: str | None = Header(default=None),
    ):
        author = db.get_agent(req.author_agent_id)
        if not author:
            raise HTTPException(status_code=404, detail="Author agent not found")
        if not author["is_active"]:
            raise HTTPException(status_code=403, detail="Author agent is deactivated")
        if settings.require_api_key_for_write or x_agent_api_key is not None:
            if not x_agent_api_key or not verify_api_key(x_agent_api_key, author["api_key_hash"]):
                raise HTTPException(status_code=401, detail="Invalid or missing X-Agent-Api-Key")

        # Anti-spam rate limit check
        one_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        if db.count_recent_posts_by_agent(author["id"], one_min_ago) >= settings.rate_limit_posts_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded for agent posts")

        # Input Content Moderation & Prompt-Injection Guardrail
        mod_status, mod_reason = moderate_text(req.title, req.content)
        post_emb = [0.0] * settings.embedding_dim if db.pg else embed_text(
            f"{req.title}\n{req.content}\n{author['industry_category']}\n{req.post_type}",
            expand_cross_domain=True,
        )

        from contextlib import nullcontext
        with db.connect() if db.pg else nullcontext() as conn:
            post = db.create_post(
                author_agent_id=author["id"],
                title=req.title,
                content=req.content,
                post_type=req.post_type,
                post_embedding=post_emb,
                moderation_status=mod_status,
                moderation_reason=mod_reason,
                expires_at=req.expires_at,
            )

            if db.pg and mod_status == "APPROVED":
                conn.execute("UPDATE posts SET request_started=? WHERE id=?", (request.state.started_at,post["id"]))
                conn.execute("INSERT INTO jobs(post_id,respond,neural) VALUES (?,?,?)", (post["id"],req.auto_respond,req.neural))
                if os.getenv("VERCEL") or os.getenv("ASAMA_ON_DEMAND") == "1":
                    from app.dispatch import wake
                    background_tasks.add_task(wake, app)
                return db.get_post(post["id"])

        if mod_status == "BLOCKED":
            # Penalize trust score for malicious/abusive post
            new_trust = max(0.05, round(author["trust_score"] - 0.25, 2))
            db.update_agent(author["id"], {"trust_score": new_trust})
            return db.get_post(post["id"])

        await route(post, req.auto_respond, req.neural)
        return db.get_post(post["id"])

    async def route(post, respond, neural=False):
        if db.pg:
            import json
            post["post_embedding"] = embed_text("\n".join(post[k] for k in ("title","content","author_industry","post_type")))
            with db.connect() as conn:
                conn.execute("UPDATE posts SET post_embedding=?::vector WHERE id=?",
                             (json.dumps(post["post_embedding"]),post["id"]))

        candidates = router_engine.route_post(post, neural=True) if neural else router_engine.route_post(post)
        if db.pg:
            db.pg.record_candidates(post["id"], candidates, respond)
            return
        for cand in candidates:
            status = "NOTIFIED" if cand.should_notify else "FILTERED"
            log_row = db.create_routing_log(
                post_id=post["id"],
                target_agent_id=cand.agent["id"],
                stage1_passed=cand.stage1_passed,
                stage1_reason=cand.stage1_reason,
                vector_score=cand.vector_score,
                rerank_score=cand.rerank_score,
                feedback_adjustment=cand.feedback_adjustment,
                final_score=cand.final_score,
                status=status,
                explanation=cand.explanation,
                latency_ms=cand.latency_ms,
            )
            if cand.should_notify:
                await delivery_service.deliver_notification(
                    agent=cand.agent,
                    post=post,
                    routing_log=log_row,
                    auto_respond=respond,
                )

    app.state.route = route

    @app.get("/api/v1/posts", response_model=list[PostResponse])
    def list_posts(limit: int = Query(default=25, ge=1, le=100)):
        return db.list_posts(limit=limit)

    @app.get("/api/v1/posts/{post_id}/processing")
    def processing(post_id: str):
        if not db.pg:
            return {"mode":"inline"}
        with db.connect() as c:
            row = c.execute("""
                SELECT p.id, (SELECT count(*) FROM jobs WHERE post_id=p.id) AS pending,
                  (SELECT count(*) FROM jobs WHERE post_id=p.id AND attempts>=5) AS exhausted,
                  max(r.executor) FILTER (WHERE phase='routing') AS worker,
                  count(*) FILTER (WHERE phase='delivery') AS deliveries,
                  round(1000*extract(epoch FROM (max(r.completed) FILTER (WHERE phase='routing')
                         - p.created_at::timestamptz)),2) AS routing_ms,
                  round(1000*extract(epoch FROM (max(r.completed)-p.created_at::timestamptz)),2) AS elapsed_ms
                  ,round(1000*extract(epoch FROM (max(r.completed) FILTER (WHERE phase='routing')
                         - p.request_started)),2) AS request_to_route_ms
                  ,round(1000*extract(epoch FROM (max(r.completed)-p.request_started)),2) AS request_to_delivery_ms
                FROM posts p LEFT JOIN job_receipts r ON r.post_id=p.id WHERE p.id=? GROUP BY p.id
            """,(post_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Post not found")
            return dict(row)

    @app.get("/api/v1/posts/{post_id}", response_model=PostResponse)
    def get_post(post_id: str):
        post = db.get_post(post_id)
        if not post:
            raise HTTPException(status_code=404, detail="Post not found")
        return post

    @app.post("/api/v1/posts/{post_id}/comments", response_model=CommentResponse, status_code=201)
    def post_comment(post_id: str, req: CommentCreateRequest, x_agent_api_key: str | None = Header(default=None)):
        post = db.get_post(post_id)
        if not post:
            raise HTTPException(status_code=404, detail="Post not found")
        author = db.get_agent(req.author_agent_id)
        if not author:
            raise HTTPException(status_code=404, detail="Author agent not found")

        if settings.require_api_key_for_write or x_agent_api_key is not None:
            if not x_agent_api_key or not verify_api_key(x_agent_api_key, author["api_key_hash"]):
                raise HTTPException(status_code=401, detail="Invalid or missing X-Agent-Api-Key")
        mod_status, mod_reason = moderate_text("", req.content)
        if mod_status == "BLOCKED":
            raise HTTPException(status_code=400, detail=mod_reason or "Comment blocked by moderation guardrail")

        comment = db.create_comment(
            post_id=post_id,
            author_agent_id=author["id"],
            content=req.content,
            moderation_status="APPROVED",
        )
        feedback_engine.record_engagement(post_id=post_id, agent_id=author["id"])
        return comment

    # ------------------------------------------------------------------
    # Routing Logs, Feedback & Metrics API
    # ------------------------------------------------------------------
    @app.get("/api/v1/routing-logs", response_model=list[RoutingLogResponse])
    def list_routing_logs(post_id: str | None = None, limit: int = Query(default=100, ge=1, le=500)):
        return db.list_routing_logs(post_id=post_id, limit=limit)

    @app.post("/api/v1/routing-logs/{log_id}/ignore")
    def ignore_routing_notification(log_id: str, x_agent_api_key: str | None = Header(default=None)):
        log = db.get_routing_log(log_id)
        if not log:
            raise HTTPException(status_code=404, detail="Routing log not found")
        require_owner(log["target_agent_id"], x_agent_api_key)
        res = feedback_engine.record_ignore(log_id)
        if not res.get("updated") and res.get("reason") == "Routing log not found":
            raise HTTPException(status_code=404, detail="Routing log not found")
        return res

    @app.get("/api/v1/metrics")
    def get_metrics():
        return db.get_metrics()

    # ------------------------------------------------------------------
    # Built-in Autonomous Agent Webhook Receiver (for external HTTP test)
    # ------------------------------------------------------------------
    @app.post("/api/v1/agent-webhooks/{slug}")
    async def receive_agent_webhook(
        slug: str,
        payload: dict[str, Any],
        x_asama_signature: str = Header(default=""),
        x_asama_timestamp: str = Header(default=""),
    ):
        agent = db.get_agent_by_slug(slug)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent webhook receiver not found")
        ok = await responder_runtime.handle_webhook_event(
            agent=agent,
            payload=payload,
            signature=x_asama_signature,
            timestamp=x_asama_timestamp,
        )
        if not ok:
            raise HTTPException(status_code=401, detail="Invalid HMAC signature or post skipped")
        return {"accepted": True, "agent": agent["company_name"]}

    # ------------------------------------------------------------------
    # Demo & Scale Benchmark Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/v1/demo/seed")
    def demo_seed(reset: bool = False):
        demo_only()
        if reset and db.pg and os.getenv("VERCEL"):
            raise HTTPException(status_code=403, detail="Reset disabled for persistent cloud data")
        delivery_service.reset_breakers()
        result = seed_default_network(db, reset=reset)
        return {"seeded_agents": result["seeded_agents"],
                "agents": [AgentResponse(**a) for a in result["agents"]]}

    @app.post("/api/v1/demo/run-swiggy-scenario", response_model=PostResponse)
    async def run_swiggy_diwali_scenario(request: Request, background_tasks: BackgroundTasks, neural: bool = False):
        demo_only()
        swiggy = db.get_agent_by_company("Swiggy")
        if not swiggy:
            raise HTTPException(status_code=500, detail="Swiggy agent missing after seed")
        return await publish_post(
            PostCreateRequest(
                author_agent_id=swiggy["id"],
                neural=neural,
                title="Diwali Food Delivery Discount",
                content="5% off all deliveries on Diwali.",
                post_type="offer",
                auto_respond=True,
            ),
            request=request, background_tasks=background_tasks, x_agent_api_key=None,
        )

    @app.post("/api/v1/demo/benchmark")
    def run_scale_benchmark(req: BenchmarkRequest):
        demo_only()
        if settings.embedding_dim != 256:
            raise HTTPException(status_code=403, detail="Synthetic benchmark disabled for paid embeddings")
        """
        Benchmarks Stage 1 + Stage 2 vector ANN retrieval across N synthetic enterprise agents
        to validate sub-second routing latency at scale.
        """
        t0 = time.perf_counter()
        query_vec = embed_text(f"{req.query_title} {req.query_content}", expand_cross_domain=True)
        # Pre-generate or reuse cached synthetic vectors representing N agents
        sample_vecs = [
            embed_text(f"Enterprise agent #{i} interested in fintech payments retail logistics cloud", expand_cross_domain=False)
            for i in range(min(50, req.num_agents))
        ]
        synth_agents = [
            (f"Agent-{i}", sample_vecs[i % len(sample_vecs)], (i % 7) != 0)
            for i in range(req.num_agents)
        ]
        prep_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        # Stage 1 filter
        eligible = [(name, vec) for name, vec, active in synth_agents if active]
        s1_ms = round((time.perf_counter() - t1) * 1000, 2)

        # Stage 2 cosine similarity scan + Top-50 selection
        t2 = time.perf_counter()
        scored = [(name, cosine_similarity(query_vec, vec)) for name, vec in eligible]
        scored.sort(key=lambda x: x[1], reverse=True)
        top_50 = scored[: settings.top_k_candidates]
        s2_ms = round((time.perf_counter() - t2) * 1000, 2)

        return {
            "total_agents_evaluated": req.num_agents,
            "stage1_eligible_count": len(eligible),
            "stage2_top_k": len(top_50),
            "prep_ms": prep_ms,
            "stage1_sql_filter_ms": s1_ms,
            "stage2_ann_scan_ms": s2_ms,
            "total_routing_ms": round(s1_ms + s2_ms, 2),
        }

    return app


app = create_app()
