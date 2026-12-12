from __future__ import annotations

import json
from typing import Any

from app.config import settings
from app.db import Database
from app.embeddings import add_vectors, embed_text, normalize_vector


class FeedbackEngine:
    """
    Closed-loop feedback learning:
      - Positive engagement (agent comments on a routed post) reinforces the agent's
        dynamic preference_offset toward the post embedding.
      - Repeated ignores (agent ignores >= N notifications) apply a negative gradient
        shift away from ignored post embeddings to reduce future noise.
    """

    def __init__(self, db: Database) -> None:
        self.db = db

    def _get_post_embedding(self, post_id: str) -> list[float] | None:
        post = self.db.get_post(post_id, include_embedding=True)
        if not post:
            return None
        if post.get("post_embedding"):
            return post["post_embedding"]
        return embed_text(f"{post['title']}\n{post['content']}", expand_cross_domain=True)

    def record_engagement(self, post_id: str, agent_id: str) -> dict[str, Any]:
        agent = self.db.get_agent(agent_id)
        post_emb = self._get_post_embedding(post_id)
        if not agent or not post_emb:
            return {"updated": False}

        current_offset = agent.get("preference_offset") or [0.0] * len(post_emb)
        # Positive reinforcement shift toward engaged post topic
        new_offset = add_vectors(current_offset, post_emb, weight_b=settings.feedback_positive_alpha)
        # Bound offset norm so it nudges preferences without erasing the core manifesto
        norm_sq = sum(x * x for x in new_offset)
        if norm_sq > 0.64:
            normed = normalize_vector(new_offset)
            new_offset = [x * 0.8 for x in normed]

        self.db.update_agent(agent_id, {"preference_offset": new_offset})
        return {"updated": True, "direction": "positive", "agent_id": agent_id}

    def record_ignore(self, routing_log_id: str) -> dict[str, Any]:
        log = self.db.get_routing_log(routing_log_id)
        if not log:
            return {"updated": False, "reason": "Routing log not found"}

        self.db.update_routing_log_status(routing_log_id, "IGNORED")
        agent_id = log["target_agent_id"]
        post_id = log["post_id"]

        # Count ignored notifications for this agent
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM routing_logs WHERE target_agent_id = ? AND status = 'IGNORED'",
                (agent_id,),
            ).fetchone()
            ignore_count = int(row["cnt"]) if row else 0

        agent = self.db.get_agent(agent_id)
        post_emb = self._get_post_embedding(post_id)
        if not agent or not post_emb:
            return {"updated": False, "ignore_count": ignore_count}

        # Apply negative gradient shift once ignore threshold is reached (or immediately on repeated ignores)
        applied_shift = False
        if ignore_count >= settings.feedback_ignore_threshold:
            current_offset = agent.get("preference_offset") or [0.0] * len(post_emb)
            new_offset = add_vectors(current_offset, post_emb, weight_b=-settings.feedback_negative_beta)
            norm_sq = sum(x * x for x in new_offset)
            if norm_sq > 0.81:
                normed = normalize_vector(new_offset)
                new_offset = [x * 0.9 for x in normed]
            self.db.update_agent(agent_id, {"preference_offset": new_offset})
            applied_shift = True

        return {
            "updated": True,
            "direction": "negative" if applied_shift else "recorded",
            "ignore_count": ignore_count,
            "negative_shift_applied": applied_shift,
            "agent_id": agent_id,
        }
