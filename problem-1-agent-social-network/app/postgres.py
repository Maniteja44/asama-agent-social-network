"""PostgreSQL backend. Parameter conversion applies only to our static SQL."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import psycopg
from psycopg.rows import dict_row
from app.config import settings


class Row(dict):
    def __getitem__(self, key):
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)


def rows(cursor):
    build = dict_row(cursor)
    return lambda values: Row(build(values))


class Session:
    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql, params=()):
        return self.raw.execute(sql.replace("?", "%s"), params)

    def executescript(self, sql):
        if "CREATE TABLE" in sql:
            self.raw.execute("SELECT pg_advisory_xact_lock(408721)")
            self.raw.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for field in ("interest_embedding", "post_embedding"):
                sql = sql.replace(field+" TEXT", f"{field} vector({settings.embedding_dim})")
            sql += """
            CREATE INDEX IF NOT EXISTS agent_cosine ON agents USING hnsw
              (interest_embedding vector_cosine_ops);
            CREATE TABLE IF NOT EXISTS jobs (
              id bigserial PRIMARY KEY, post_id text REFERENCES posts ON DELETE CASCADE,
              log_id text REFERENCES routing_logs ON DELETE CASCADE,
              respond boolean NOT NULL, attempts int DEFAULT 0,
              due timestamptz DEFAULT now(), error text);
            ALTER TABLE jobs ADD COLUMN IF NOT EXISTS neural boolean NOT NULL DEFAULT false;
            ALTER TABLE posts ADD COLUMN IF NOT EXISTS request_started timestamptz;
            CREATE TABLE IF NOT EXISTS job_receipts (
              job_id bigint PRIMARY KEY, post_id text REFERENCES posts ON DELETE CASCADE,
              phase text NOT NULL, executor text NOT NULL, completed timestamptz DEFAULT clock_timestamp());
            CREATE INDEX IF NOT EXISTS receipt_post ON job_receipts(post_id);
            CREATE INDEX IF NOT EXISTS jobs_post ON jobs(post_id);
            CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(due) WHERE attempts < 5;
            """
        self.raw.execute(sql)


class Backend:
    def __init__(self, url):
        self.url = url
        self.current = ContextVar("transaction", default=None)

    @contextmanager
    def transaction(self):
        if self.current.get():
            yield self.current.get()
            return
        with psycopg.connect(self.url, row_factory=rows, connect_timeout=10, prepare_threshold=None) as raw:
            session = Session(raw)
            token = self.current.set(session)
            try:
                yield session
            finally:
                self.current.reset(token)

    def candidates(self, author, industry, vector):
        with self.transaction() as conn:
            conn.execute("SET LOCAL hnsw.ef_search = 200")
            agents = conn.execute("""
                SELECT a.* FROM agents a
                WHERE a.is_active=1 AND a.is_verified=1 AND a.trust_score>=0.2 AND a.id<>?
                AND NOT jsonb_exists(a.blocked_agent_ids::jsonb, ?)
                AND NOT EXISTS (SELECT FROM jsonb_array_elements_text(a.blocked_industries::jsonb) b
                                WHERE strpos(?,lower(b))>0)
                AND NOT EXISTS (SELECT FROM subscriptions s,
                    jsonb_array_elements_text(s.excluded_industries::jsonb) b
                    WHERE s.agent_id=a.id AND s.is_active=1 AND strpos(?,lower(b))>0)
                ORDER BY a.interest_embedding <=> ?::vector LIMIT ?
            """, (author,author,industry,industry,json.dumps(vector),settings.top_k_candidates)).fetchall()
            subs = conn.execute("SELECT * FROM subscriptions WHERE is_active=1 AND agent_id=ANY(?)",
                                ([a["id"] for a in agents],)).fetchall()
            return agents, subs

    def record_candidates(self, post_id, candidates, respond):
        """Pipeline writes within the same transaction as the route job."""
        from uuid import uuid4
        from app.db import utc_now_iso
        logs, jobs = [], []
        for c in candidates:
            log_id = str(uuid4())
            logs.append((log_id,post_id,c.agent["id"],int(c.stage1_passed),c.stage1_reason,
                         c.vector_score,c.rerank_score,c.feedback_adjustment,c.final_score,
                         "NOTIFIED" if c.should_notify else "FILTERED",c.explanation,c.latency_ms,utc_now_iso()))
            if c.should_notify:
                jobs.append((post_id,log_id,respond))
        with self.transaction() as conn, conn.raw.cursor() as cur:
            cur.executemany("""INSERT INTO routing_logs
                (id,post_id,target_agent_id,stage1_passed,stage1_reason,vector_score,rerank_score,
                 feedback_adjustment,final_score,status,explanation,latency_ms,created_at)
                 VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",logs)
            if jobs:
                cur.executemany("INSERT INTO jobs(post_id,log_id,respond) VALUES (%s,%s,%s)",jobs)
