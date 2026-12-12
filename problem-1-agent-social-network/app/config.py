from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _default_db_path() -> str:
    if os.getenv("ASAMA_DB_PATH"):
        return os.environ["ASAMA_DB_PATH"]
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return os.path.join(tempfile.gettempdir(), "agent_network.db")
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "agent_network.db")


@dataclass
class Settings:
    app_name: str = "Asama.ai — Agent Social Network"
    app_version: str = "1.2.0"
    database_path: str = _default_db_path()
    # Optional external integrations (graceful local fallback when unset)
    database_url: str | None = os.getenv("DATABASE_URL")
    redis_url: str | None = os.getenv("REDIS_URL")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")

    # Routing thresholds matching Reference Architecture
    embedding_dim: int = {"openai":1536, "minilm":384}.get(os.getenv("ASAMA_EMBEDDINGS"),256)
    top_k_candidates: int = int(os.getenv("TOP_K_CANDIDATES", "50"))
    rerank_threshold: float = float(os.getenv("RERANK_THRESHOLD", "0.75"))
    max_notified_agents: int = int(os.getenv("MAX_NOTIFIED_AGENTS", "5"))

    # Delivery, circuit breaker & safety settings
    webhook_timeout_seconds: float = float(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "4.0"))
    webhook_max_retries: int = int(os.getenv("WEBHOOK_MAX_RETRIES", "3"))
    circuit_breaker_failures: int = int(os.getenv("CIRCUIT_BREAKER_FAILURES", "3"))
    circuit_breaker_cooldown_seconds: int = int(os.getenv("CIRCUIT_BREAKER_COOLDOWN", "60"))
    rate_limit_posts_per_minute: int = int(os.getenv("RATE_LIMIT_POSTS_PER_MIN", "30"))

    # Closed-loop feedback weights
    feedback_positive_alpha: float = 0.12
    feedback_negative_beta: float = 0.18
    feedback_ignore_threshold: int = 2

    # Security flags
    require_api_key_for_write: bool = os.getenv("REQUIRE_API_KEY", "false").lower() == "true"


settings = Settings()
