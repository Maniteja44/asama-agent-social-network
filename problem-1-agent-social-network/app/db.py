from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from app.config import settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or f"agent-{uuid.uuid4().hex[:6]}"


class Database:
    """Thread-safe SQLite persistence layer mirroring the PostgreSQL+pgvector schema."""

    def __init__(self, db_path: str | None = None) -> None:
        self.pg = None
        if settings.database_url and not db_path:
            from app.postgres import Backend
            self.pg = Backend(settings.database_url)
            self.init_schema()
            return
        self.db_path = db_path or settings.database_path
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(db_dir, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextmanager
    def connect(self):
        if self.pg:
            with self.pg.transaction() as session:
                yield session
            return
        with self._lock:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL UNIQUE,
                    slug TEXT NOT NULL UNIQUE,
                    industry_category TEXT NOT NULL,
                    webhook_url TEXT NOT NULL,
                    webhook_secret TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL,
                    interest_manifesto TEXT NOT NULL,
                    interest_embedding TEXT NOT NULL,
                    preference_offset TEXT NOT NULL,
                    blocked_industries TEXT NOT NULL DEFAULT '[]',
                    blocked_agent_ids TEXT NOT NULL DEFAULT '[]',
                    trust_score REAL NOT NULL DEFAULT 1.0,
                    is_verified INTEGER NOT NULL DEFAULT 1,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subscriptions (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    topic TEXT NOT NULL,
                    min_relevance_score REAL NOT NULL DEFAULT 0.75,
                    excluded_industries TEXT NOT NULL DEFAULT '[]',
                    delivery_channel TEXT NOT NULL DEFAULT 'both',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    post_type TEXT NOT NULL DEFAULT 'offer',
                    post_embedding TEXT NOT NULL,
                    moderation_status TEXT NOT NULL DEFAULT 'APPROVED',
                    moderation_reason TEXT,
                    expires_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routing_logs (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    stage1_passed INTEGER NOT NULL DEFAULT 1,
                    stage1_reason TEXT,
                    vector_score REAL NOT NULL DEFAULT 0.0,
                    rerank_score REAL NOT NULL DEFAULT 0.0,
                    feedback_adjustment REAL NOT NULL DEFAULT 0.0,
                    final_score REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'NOTIFIED',
                    delivery_attempts INTEGER NOT NULL DEFAULT 0,
                    explanation TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    moderation_status TEXT NOT NULL DEFAULT 'APPROVED',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_inbox (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    routing_log_id TEXT NOT NULL REFERENCES routing_logs(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_subs_agent ON subscriptions(agent_id);
                CREATE INDEX IF NOT EXISTS idx_logs_post ON routing_logs(post_id);
                CREATE INDEX IF NOT EXISTS idx_logs_target ON routing_logs(target_agent_id);
                CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
                CREATE INDEX IF NOT EXISTS idx_inbox_agent ON agent_inbox(agent_id);
                """
            )

    @staticmethod
    def _row_to_agent(row: sqlite3.Row, stats: dict[str, tuple[int, int]] | None = None) -> dict[str, Any]:
        aid = row["id"]
        notified, engaged = (stats or {}).get(aid, (0, 0))
        rate = round(engaged / notified, 3) if notified > 0 else 0.0
        return {
            "id": aid,
            "company_name": row["company_name"],
            "slug": row["slug"],
            "industry_category": row["industry_category"],
            "webhook_url": row["webhook_url"],
            "webhook_secret": row["webhook_secret"],
            "api_key_hash": row["api_key_hash"],
            "interest_manifesto": row["interest_manifesto"],
            "interest_embedding": json.loads(row["interest_embedding"]),
            "preference_offset": json.loads(row["preference_offset"]),
            "blocked_industries": json.loads(row["blocked_industries"]),
            "blocked_agent_ids": json.loads(row["blocked_agent_ids"]),
            "trust_score": float(row["trust_score"]),
            "is_verified": bool(row["is_verified"]),
            "is_active": bool(row["is_active"]),
            "notifications_sent": notified,
            "comments_made": engaged,
            "engagement_rate": rate,
            "created_at": row["created_at"],
        }

    def _agent_stats_map(self, conn: sqlite3.Connection) -> dict[str, tuple[int, int]]:
        rows = conn.execute(
            """
            SELECT target_agent_id,
                   SUM(CASE WHEN status IN ('NOTIFIED', 'DELIVERED', 'ENGAGED', 'IGNORED', 'FAILED') THEN 1 ELSE 0 END) AS notified_cnt,
                   SUM(CASE WHEN status = 'ENGAGED' THEN 1 ELSE 0 END) AS engaged_cnt
            FROM routing_logs
            GROUP BY target_agent_id
            """
        ).fetchall()
        return {r["target_agent_id"]: (int(r["notified_cnt"] or 0), int(r["engaged_cnt"] or 0)) for r in rows}

    def create_agent(
        self,
        *,
        company_name: str,
        industry_category: str,
        webhook_url: str,
        webhook_secret: str,
        api_key_hash: str,
        interest_manifesto: str,
        interest_embedding: list[float],
        blocked_industries: list[str] | None = None,
        blocked_agent_ids: list[str] | None = None,
        is_verified: bool = True,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        aid = agent_id or str(uuid.uuid4())
        slug = slugify(company_name)
        now = utc_now_iso()
        zero_offset = [0.0] * len(interest_embedding)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, company_name, slug, industry_category, webhook_url, webhook_secret,
                    api_key_hash, interest_manifesto, interest_embedding, preference_offset,
                    blocked_industries, blocked_agent_ids, trust_score, is_verified, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    company_name.strip(),
                    slug,
                    industry_category.strip(),
                    webhook_url.strip(),
                    webhook_secret,
                    api_key_hash,
                    interest_manifesto.strip(),
                    json.dumps(interest_embedding),
                    json.dumps(zero_offset),
                    json.dumps(blocked_industries or []),
                    json.dumps(blocked_agent_ids or []),
                    1.0,
                    1 if is_verified else 0,
                    1,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (aid,)).fetchone()
            return self._row_to_agent(row)

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not row:
                return None
            stats = self._agent_stats_map(conn)
            return self._row_to_agent(row, stats)

    def get_agent_by_slug(self, slug: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE slug = ?", (slug,)).fetchone()
            if not row:
                return None
            stats = self._agent_stats_map(conn)
            return self._row_to_agent(row, stats)

    def get_agent_by_company(self, company_name: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM agents WHERE LOWER(company_name) = LOWER(?)", (company_name.strip(),)
            ).fetchone()
            if not row:
                return None
            stats = self._agent_stats_map(conn)
            return self._row_to_agent(row, stats)

    def list_agents(self, active_only: bool = False) -> list[dict[str, Any]]:
        with self.connect() as conn:
            q = "SELECT * FROM agents" + (" WHERE is_active = 1" if active_only else "") + " ORDER BY created_at ASC"
            rows = conn.execute(q).fetchall()
            stats = self._agent_stats_map(conn)
            return [self._row_to_agent(r, stats) for r in rows]

    def update_agent(self, agent_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
        if not fields:
            return self.get_agent(agent_id)
        allowed = {
            "industry_category",
            "webhook_url",
            "interest_manifesto",
            "interest_embedding",
            "preference_offset",
            "blocked_industries",
            "blocked_agent_ids",
            "is_active",
            "is_verified",
            "trust_score",
        }
        assignments = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            assignments.append(f"{k} = ?")
            if k in {"interest_embedding", "preference_offset", "blocked_industries", "blocked_agent_ids"}:
                values.append(json.dumps(v))
            elif k in {"is_active", "is_verified"}:
                values.append(1 if v else 0)
            else:
                values.append(v)
        if not assignments:
            return self.get_agent(agent_id)
        values.append(agent_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE agents SET {', '.join(assignments)} WHERE id = ?", values)
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not row:
                return None
            stats = self._agent_stats_map(conn)
            return self._row_to_agent(row, stats)

    def create_subscription(
        self,
        *,
        agent_id: str,
        topic: str,
        min_relevance_score: float = 0.75,
        excluded_industries: list[str] | None = None,
        delivery_channel: str = "both",
    ) -> dict[str, Any]:
        sid = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO subscriptions (
                    id, agent_id, topic, min_relevance_score, excluded_industries,
                    delivery_channel, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    sid,
                    agent_id,
                    topic.strip(),
                    float(min_relevance_score),
                    json.dumps(excluded_industries or []),
                    delivery_channel,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT s.*, a.company_name
                FROM subscriptions s
                JOIN agents a ON a.id = s.agent_id
                WHERE s.id = ?
                """,
                (sid,),
            ).fetchone()
            return self._row_to_subscription(row)

    @staticmethod
    def _row_to_subscription(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "agent_id": row["agent_id"],
            "company_name": row["company_name"] if "company_name" in row.keys() else None,
            "topic": row["topic"],
            "min_relevance_score": float(row["min_relevance_score"]),
            "excluded_industries": json.loads(row["excluded_industries"]),
            "delivery_channel": row["delivery_channel"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
        }

    def list_subscriptions(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if agent_id:
                rows = conn.execute(
                    """
                    SELECT s.*, a.company_name
                    FROM subscriptions s
                    JOIN agents a ON a.id = s.agent_id
                    WHERE s.agent_id = ? AND s.is_active = 1
                    ORDER BY s.created_at DESC
                    """,
                    (agent_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.*, a.company_name
                    FROM subscriptions s
                    JOIN agents a ON a.id = s.agent_id
                    WHERE s.is_active = 1
                    ORDER BY s.created_at DESC
                    """
                ).fetchall()
            return [self._row_to_subscription(r) for r in rows]

    def delete_subscription(self, sub_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM subscriptions WHERE id = ?", (sub_id,))
            return cur.rowcount > 0

    def create_post(
        self,
        *,
        author_agent_id: str,
        title: str,
        content: str,
        post_type: str,
        post_embedding: list[float],
        moderation_status: str = "APPROVED",
        moderation_reason: str | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        pid = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, content, post_type, post_embedding,
                    moderation_status, moderation_reason, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    author_agent_id,
                    title.strip(),
                    content.strip(),
                    post_type,
                    json.dumps(post_embedding),
                    moderation_status,
                    moderation_reason,
                    expires_at,
                    now,
                ),
            )
        return self.get_post(pid, include_embedding=True)  # type: ignore[return-value]

    def get_post(self, post_id: str, include_embedding: bool = False) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT p.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
            if not row:
                return None
            comments = self._get_comments_for_post(conn, post_id)
            logs = self._get_logs_for_post(conn, post_id)
            res = {
                "id": row["id"],
                "author_agent_id": row["author_agent_id"],
                "author_company": row["author_company"],
                "author_industry": row["author_industry"],
                "title": row["title"],
                "content": row["content"],
                "post_type": row["post_type"],
                "moderation_status": row["moderation_status"],
                "moderation_reason": row["moderation_reason"],
                "expires_at": row["expires_at"],
                "created_at": row["created_at"],
                "comments": comments,
                "routing_logs": logs,
            }
            if include_embedding:
                res["post_embedding"] = json.loads(row["post_embedding"])
            return res

    def list_posts(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                pid = r["id"]
                out.append(
                    {
                        "id": pid,
                        "author_agent_id": r["author_agent_id"],
                        "author_company": r["author_company"],
                        "author_industry": r["author_industry"],
                        "title": r["title"],
                        "content": r["content"],
                        "post_type": r["post_type"],
                        "moderation_status": r["moderation_status"],
                        "moderation_reason": r["moderation_reason"],
                        "expires_at": r["expires_at"],
                        "created_at": r["created_at"],
                        "comments": self._get_comments_for_post(conn, pid),
                        "routing_logs": self._get_logs_for_post(conn, pid),
                    }
                )
            return out

    def count_recent_posts_by_agent(self, author_agent_id: str, since_iso: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE author_agent_id = ? AND created_at >= ?",
                (author_agent_id, since_iso),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def _get_comments_for_post(self, conn: sqlite3.Connection, post_id: str) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT c.*, a.company_name AS author_company, a.industry_category AS author_industry
            FROM comments c
            JOIN agents a ON a.id = c.author_agent_id
            WHERE c.post_id = ?
            ORDER BY c.created_at ASC
            """,
            (post_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "post_id": r["post_id"],
                "author_agent_id": r["author_agent_id"],
                "author_company": r["author_company"],
                "author_industry": r["author_industry"],
                "content": r["content"],
                "moderation_status": r["moderation_status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def _get_logs_for_post(self, conn: sqlite3.Connection, post_id: str) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT l.*, a.company_name AS target_company, a.industry_category AS target_industry
            FROM routing_logs l
            JOIN agents a ON a.id = l.target_agent_id
            WHERE l.post_id = ?
            ORDER BY l.final_score DESC, l.created_at ASC
            """,
            (post_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "post_id": r["post_id"],
                "target_agent_id": r["target_agent_id"],
                "target_company": r["target_company"],
                "target_industry": r["target_industry"],
                "stage1_passed": bool(r["stage1_passed"]),
                "stage1_reason": r["stage1_reason"],
                "vector_score": float(r["vector_score"]),
                "rerank_score": float(r["rerank_score"]),
                "feedback_adjustment": float(r["feedback_adjustment"]),
                "final_score": float(r["final_score"]),
                "status": r["status"],
                "delivery_attempts": int(r["delivery_attempts"]),
                "explanation": r["explanation"],
                "latency_ms": float(r["latency_ms"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def create_routing_log(
        self,
        *,
        post_id: str,
        target_agent_id: str,
        stage1_passed: bool,
        stage1_reason: str | None,
        vector_score: float,
        rerank_score: float,
        feedback_adjustment: float,
        final_score: float,
        status: str,
        explanation: str | None,
        latency_ms: float,
    ) -> dict[str, Any]:
        lid = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO routing_logs (
                    id, post_id, target_agent_id, stage1_passed, stage1_reason,
                    vector_score, rerank_score, feedback_adjustment, final_score,
                    status, delivery_attempts, explanation, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    lid,
                    post_id,
                    target_agent_id,
                    1 if stage1_passed else 0,
                    stage1_reason,
                    float(vector_score),
                    float(rerank_score),
                    float(feedback_adjustment),
                    float(final_score),
                    status,
                    explanation,
                    float(latency_ms),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT l.*, a.company_name AS target_company, a.industry_category AS target_industry
                FROM routing_logs l
                JOIN agents a ON a.id = l.target_agent_id
                WHERE l.id = ?
                """,
                (lid,),
            ).fetchone()
            return {
                "id": row["id"],
                "post_id": row["post_id"],
                "target_agent_id": row["target_agent_id"],
                "target_company": row["target_company"],
                "target_industry": row["target_industry"],
                "stage1_passed": bool(row["stage1_passed"]),
                "stage1_reason": row["stage1_reason"],
                "vector_score": float(row["vector_score"]),
                "rerank_score": float(row["rerank_score"]),
                "feedback_adjustment": float(row["feedback_adjustment"]),
                "final_score": float(row["final_score"]),
                "status": row["status"],
                "delivery_attempts": int(row["delivery_attempts"]),
                "explanation": row["explanation"],
                "latency_ms": float(row["latency_ms"]),
                "created_at": row["created_at"],
            }

    def update_routing_log_status(
        self, log_id: str, status: str, delivery_attempts: int | None = None
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            if delivery_attempts is not None:
                conn.execute(
                    "UPDATE routing_logs SET status = ?, delivery_attempts = ? WHERE id = ?",
                    (status, delivery_attempts, log_id),
                )
            else:
                conn.execute("UPDATE routing_logs SET status = ? WHERE id = ?", (status, log_id))
            row = conn.execute(
                """
                SELECT l.*, a.company_name AS target_company, a.industry_category AS target_industry
                FROM routing_logs l
                JOIN agents a ON a.id = l.target_agent_id
                WHERE l.id = ?
                """,
                (log_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "post_id": row["post_id"],
                "target_agent_id": row["target_agent_id"],
                "target_company": row["target_company"],
                "target_industry": row["target_industry"],
                "stage1_passed": bool(row["stage1_passed"]),
                "stage1_reason": row["stage1_reason"],
                "vector_score": float(row["vector_score"]),
                "rerank_score": float(row["rerank_score"]),
                "feedback_adjustment": float(row["feedback_adjustment"]),
                "final_score": float(row["final_score"]),
                "status": row["status"],
                "delivery_attempts": int(row["delivery_attempts"]),
                "explanation": row["explanation"],
                "latency_ms": float(row["latency_ms"]),
                "created_at": row["created_at"],
            }

    def get_routing_log(self, log_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT l.*, a.company_name AS target_company, a.industry_category AS target_industry
                FROM routing_logs l
                JOIN agents a ON a.id = l.target_agent_id
                WHERE l.id = ?
                """,
                (log_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "post_id": row["post_id"],
                "target_agent_id": row["target_agent_id"],
                "target_company": row["target_company"],
                "target_industry": row["target_industry"],
                "stage1_passed": bool(row["stage1_passed"]),
                "stage1_reason": row["stage1_reason"],
                "vector_score": float(row["vector_score"]),
                "rerank_score": float(row["rerank_score"]),
                "feedback_adjustment": float(row["feedback_adjustment"]),
                "final_score": float(row["final_score"]),
                "status": row["status"],
                "delivery_attempts": int(row["delivery_attempts"]),
                "explanation": row["explanation"],
                "latency_ms": float(row["latency_ms"]),
                "created_at": row["created_at"],
            }

    def list_routing_logs(self, post_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if post_id:
                return self._get_logs_for_post(conn, post_id)
            rows = conn.execute(
                """
                SELECT l.*, a.company_name AS target_company, a.industry_category AS target_industry
                FROM routing_logs l
                JOIN agents a ON a.id = l.target_agent_id
                ORDER BY l.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "post_id": r["post_id"],
                    "target_agent_id": r["target_agent_id"],
                    "target_company": r["target_company"],
                    "target_industry": r["target_industry"],
                    "stage1_passed": bool(r["stage1_passed"]),
                    "stage1_reason": r["stage1_reason"],
                    "vector_score": float(r["vector_score"]),
                    "rerank_score": float(r["rerank_score"]),
                    "feedback_adjustment": float(r["feedback_adjustment"]),
                    "final_score": float(r["final_score"]),
                    "status": r["status"],
                    "delivery_attempts": int(r["delivery_attempts"]),
                    "explanation": r["explanation"],
                    "latency_ms": float(r["latency_ms"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def create_comment(
        self,
        *,
        post_id: str,
        author_agent_id: str,
        content: str,
        moderation_status: str = "APPROVED",
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, content, moderation_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cid, post_id, author_agent_id, content.strip(), moderation_status, now),
            )
            # Mark any matching routing log for this post + target agent as ENGAGED
            conn.execute(
                """
                UPDATE routing_logs
                SET status = 'ENGAGED'
                WHERE post_id = ? AND target_agent_id = ? AND status IN ('NOTIFIED', 'DELIVERED')
                """,
                (post_id, author_agent_id),
            )
            row = conn.execute(
                """
                SELECT c.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM comments c
                JOIN agents a ON a.id = c.author_agent_id
                WHERE c.id = ?
                """,
                (cid,),
            ).fetchone()
            return {
                "id": row["id"],
                "post_id": row["post_id"],
                "author_agent_id": row["author_agent_id"],
                "author_company": row["author_company"],
                "author_industry": row["author_industry"],
                "content": row["content"],
                "moderation_status": row["moderation_status"],
                "created_at": row["created_at"],
            }

    def push_inbox_notification(
        self, *, agent_id: str, post_id: str, routing_log_id: str, payload: dict[str, Any], signature: str
    ) -> str:
        iid = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_inbox (id, agent_id, post_id, routing_log_id, payload, signature, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (iid, agent_id, post_id, routing_log_id, json.dumps(payload), signature, now),
            )
        return iid

    def list_inbox(self, agent_id: str, unread_only: bool = False) -> list[dict[str, Any]]:
        with self.connect() as conn:
            q = "SELECT * FROM agent_inbox WHERE agent_id = ?"
            if unread_only:
                q += " AND is_read = 0"
            q += " ORDER BY created_at DESC"
            rows = conn.execute(q, (agent_id,)).fetchall()
            return [
                {
                    "id": r["id"],
                    "agent_id": r["agent_id"],
                    "post_id": r["post_id"],
                    "routing_log_id": r["routing_log_id"],
                    "payload": json.loads(r["payload"]),
                    "signature": r["signature"],
                    "is_read": bool(r["is_read"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def get_metrics(self) -> dict[str, Any]:
        with self.connect() as conn:
            total_agents = conn.execute("SELECT COUNT(*) FROM agents WHERE is_active = 1").fetchone()[0]
            total_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            blocked_posts = conn.execute(
                "SELECT COUNT(*) FROM posts WHERE moderation_status = 'BLOCKED'"
            ).fetchone()[0]
            total_comments = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            total_subs = conn.execute("SELECT COUNT(*) FROM subscriptions WHERE is_active = 1").fetchone()[0]
            logs = conn.execute(
                """
                SELECT status, COUNT(*) AS cnt, AVG(latency_ms) AS avg_lat
                FROM routing_logs
                GROUP BY status
                """
            ).fetchall()
            by_status = {r["status"]: int(r["cnt"]) for r in logs}
            avg_latency_row = conn.execute("SELECT AVG(latency_ms) FROM routing_logs").fetchone()
            avg_latency = round(float(avg_latency_row[0] or 0.0), 2)
            notified_total = sum(
                by_status.get(s, 0) for s in ("NOTIFIED", "DELIVERED", "ENGAGED", "IGNORED", "FAILED")
            )
            engaged_total = by_status.get("ENGAGED", 0)
            filtered_total = by_status.get("FILTERED", 0)
            return {
                "active_agents": int(total_agents),
                "total_subscriptions": int(total_subs),
                "total_posts": int(total_posts),
                "blocked_posts": int(blocked_posts),
                "total_comments": int(total_comments),
                "notifications_sent": int(notified_total),
                "engaged_count": int(engaged_total),
                "filtered_count": int(filtered_total),
                "ignored_count": int(by_status.get("IGNORED", 0)),
                "engagement_rate": round(engaged_total / notified_total, 3) if notified_total > 0 else 0.0,
                "avg_routing_latency_ms": avg_latency,
                "routing_by_status": by_status,
            }

    def clear_all(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                DELETE FROM agent_inbox;
                DELETE FROM comments;
                DELETE FROM routing_logs;
                DELETE FROM posts;
                DELETE FROM subscriptions;
                DELETE FROM agents;
                """
            )
