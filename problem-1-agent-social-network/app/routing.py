from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.db import Database
from app.embeddings import (
    CROSS_DOMAIN_AFFINITY,
    add_vectors,
    cosine_similarity,
    embed_text,
    extract_concept_scores,
    normalize_vector,
)


@dataclass
class RoutingCandidateResult:
    agent: dict[str, Any]
    stage1_passed: bool
    stage1_reason: str | None
    vector_score: float
    rerank_score: float
    feedback_adjustment: float
    final_score: float
    should_notify: bool
    explanation: str
    latency_ms: float


def _concept_complementarity(post_concepts: dict[str, float], agent_concepts: dict[str, float]) -> tuple[float, list[str]]:
    """
    Computes semantic complementarity between post intent/vertical and target agent's manifesto.
    Captures both direct topical overlap and B2B partnership synergies
    (e.g., Food Delivery Diwali Offer <-> UPI Payments & Credit Card Cashback).
    """
    reasons: list[str] = []
    direct_overlap = 0.0
    for c, p_val in post_concepts.items():
        if c in agent_concepts:
            contrib = min(p_val, agent_concepts[c])
            direct_overlap += contrib
            if contrib >= 0.25:
                reasons.append(f"direct concept '{c}'")

    synergy_score = 0.0
    for p_c, p_val in post_concepts.items():
        affinities = CROSS_DOMAIN_AFFINITY.get(p_c, {})
        for a_c, weight in affinities.items():
            if a_c in agent_concepts:
                s = p_val * agent_concepts[a_c] * weight
                if s > 0.05:
                    synergy_score = max(synergy_score, min(1.0, s * 1.45))
                    reasons.append(f"partnership synergy '{p_c}' -> '{a_c}'")

    combined = min(1.0, 0.55 * min(1.0, direct_overlap) + 0.75 * synergy_score)
    return combined, reasons


class RelevanceRouter:
    """
    3-Stage Multi-Tier Relevance Routing Engine:
      Stage 1: Hard SQL / Metadata Guardrails
      Stage 2: Dense Vector ANN Retrieval (Top K = 50)
      Stage 3: Cross-Domain Reranker + Subscription Threshold + Feedback Loop
    """

    def __init__(self, db: Database) -> None:
        self.db = db

    def route_post(self, post: dict[str, Any], threshold: float | None = None, *, neural=False) -> list[RoutingCandidateResult]:
        t0 = time.perf_counter()
        cutoff = threshold if threshold is not None else settings.rerank_threshold

        author_id = post["author_agent_id"]
        author_industry = (post.get("author_industry") or "").lower()
        post_text = f"{post['title']}\n{post['content']}\n{post.get('post_type', 'offer')}"
        post_embedding = post.get("post_embedding") or embed_text(post_text, expand_cross_domain=True)
        post_concepts = extract_concept_scores(f"{post['title']} {post['content']} {author_industry}")

        if self.db.pg:
            rows, topics = self.db.pg.candidates(author_id, author_industry, post_embedding)
            all_agents = [self.db._row_to_agent(row) for row in rows]
            all_subs = [self.db._row_to_subscription(row) for row in topics]
        else:
            all_agents = self.db.list_agents(active_only=False)
            all_subs = self.db.list_subscriptions()
        subs_by_agent: dict[str, list[dict[str, Any]]] = {}
        for s in all_subs:
            subs_by_agent.setdefault(s["agent_id"], []).append(s)

        # ---- STAGE 1: Hard SQL / Metadata Guardrails ----
        stage1_results: list[tuple[dict[str, Any], bool, str | None]] = []
        eligible_agents: list[dict[str, Any]] = []
        for agent in all_agents:
            aid = agent["id"]
            if aid == author_id:
                stage1_results.append((agent, False, "Excluded: publishing agent itself"))
                continue
            if not agent["is_active"]:
                stage1_results.append((agent, False, "Excluded: agent deactivated"))
                continue
            if not agent["is_verified"] or agent["trust_score"] < 0.2:
                stage1_results.append((agent, False, "Excluded: unverified or low trust score"))
                continue
            if author_id in agent.get("blocked_agent_ids", []):
                stage1_results.append((agent, False, "Excluded: author agent on blocklist"))
                continue
            blocked_inds = {b.lower() for b in agent.get("blocked_industries", [])}
            agent_subs = subs_by_agent.get(aid, [])
            for s in agent_subs:
                blocked_inds.update(b.lower() for b in s.get("excluded_industries", []))
            if author_industry and any(b in author_industry for b in blocked_inds):
                stage1_results.append((agent, False, f"Excluded: industry '{post['author_industry']}' blocked"))
                continue

            stage1_results.append((agent, True, None))
            eligible_agents.append(agent)

        # ---- STAGE 2: Dense Vector ANN Search (Top K = 50) ----
        scored_stage2: list[tuple[dict[str, Any], float, float]] = []
        for agent in eligible_agents:
            base_vec = agent["interest_embedding"]
            pref_offset = agent.get("preference_offset") or [0.0] * len(base_vec)
            # Effective preference vector combines static manifesto embedding + learned feedback offset
            effective_vec = normalize_vector(add_vectors(base_vec, pref_offset, weight_b=1.0))
            base_sim = max(0.0, cosine_similarity(post_embedding, base_vec))
            eff_sim = max(0.0, cosine_similarity(post_embedding, effective_vec))
            feedback_delta = round(eff_sim - base_sim, 4)
            scored_stage2.append((agent, eff_sim, feedback_delta))

        scored_stage2.sort(key=lambda x: x[1], reverse=True)
        top_k = scored_stage2[: settings.top_k_candidates]
        from app.rank import rerank
        import os
        neural = neural or os.getenv("ASAMA_RERANKER") == "minilm"
        if neural and top_k:
            from app.neural import score, infer, warm
            warm()
            import math
            docs = [a["interest_manifesto"] + " " + " ".join(s["topic"] for s in subs_by_agent.get(a["id"], []))
                    for a, _, _ in top_k]
            values = score(post_text, docs)
            # MS MARCO probabilities are query-dependent. Use relative log-odds
            # alongside independent domain signals, never as calibrated confidence.
            logits = [math.log(max(v,1e-9)/max(1-v,1e-9)) for v in values]
            peak = max(logits)
            scores = {a["id"]: (v, math.exp((z-peak)/6))
                      for (a,_,_),v,z in zip(top_k,values,logits)}
            if settings.embedding_dim != 384:
                dense = infer("sentence-transformers",[post_text]+docs)
                dense_scores = {a["id"]:max(0,cosine_similarity(dense[0],v))
                                for (a,_,_),v in zip(top_k,dense[1:])}
        else:
            scores = rerank(post_text, [a for a, _, _ in top_k], subs_by_agent)
        top_k_ids = {a["id"] for a, _, _ in top_k}

        # ---- STAGE 3: High-Precision Cross-Domain Reranker ----
        results: list[RoutingCandidateResult] = []
        stage2_lookup = {a["id"]: (sim, fb) for a, sim, fb in scored_stage2}

        notified_candidates: list[RoutingCandidateResult] = []
        non_notified_candidates: list[RoutingCandidateResult] = []

        for agent, passed, reason in stage1_results:
            if not passed:
                elapsed = round((time.perf_counter() - t0) * 1000, 2)
                non_notified_candidates.append(
                    RoutingCandidateResult(
                        agent=agent,
                        stage1_passed=False,
                        stage1_reason=reason,
                        vector_score=0.0,
                        rerank_score=0.0,
                        feedback_adjustment=0.0,
                        final_score=0.0,
                        should_notify=False,
                        explanation=reason or "Filtered in Stage 1",
                        latency_ms=elapsed,
                    )
                )
                continue

            aid = agent["id"]
            vec_score, fb_delta = stage2_lookup[aid]
            if aid not in top_k_ids:
                elapsed = round((time.perf_counter() - t0) * 1000, 2)
                non_notified_candidates.append(
                    RoutingCandidateResult(
                        agent=agent,
                        stage1_passed=True,
                        stage1_reason=None,
                        vector_score=round(vec_score, 4),
                        rerank_score=0.0,
                        feedback_adjustment=fb_delta,
                        final_score=round(vec_score, 4),
                        should_notify=False,
                        explanation=f"Dropped outside Stage 2 Top-{settings.top_k_candidates} ANN candidates",
                        latency_ms=elapsed,
                    )
                )
                continue

            agent_text = f"{agent['industry_category']} {agent['interest_manifesto']}"
            agent_subs = subs_by_agent.get(aid, [])
            if agent_subs:
                agent_text += " " + " ".join(s["topic"] for s in agent_subs)
            agent_concepts = extract_concept_scores(agent_text)

            comp_score, comp_reasons = _concept_complementarity(post_concepts, agent_concepts)

            # Subscription threshold override (if agent configured stricter/looser threshold)
            agent_threshold = cutoff
            if agent_subs:
                agent_threshold = min(s["min_relevance_score"] for s in agent_subs)

            # Joint rerank score: blends dense ANN similarity + cross-domain partnership complementarity
            raw_rerank = min(1.0, 0.42 * vec_score + 0.68 * comp_score)
            if neural:
                probability, relative = scores[agent["id"]]
                dense_sim = vec_score if settings.embedding_dim == 384 else dense_scores[agent["id"]]
                raw_rerank = 0.55 * comp_score + 0.30 * relative + 0.15 * dense_sim
                comp_reasons = [f"MiniLM cross-encoder={probability:.6f}, dense={dense_sim:.3f}"]
            elif scores:
                raw_rerank = scores[agent["id"]]
                comp_reasons = ["Cohere rerank"]
            # Apply trust weighting and learned feedback delta
            final_score = max(0.0, min(1.0, raw_rerank * (0.85 + 0.15 * agent["trust_score"]) + 0.5 * fb_delta))

            should_notify = final_score >= agent_threshold
            if comp_reasons:
                reason_str = ", ".join(dict.fromkeys(comp_reasons))
                explanation = (
                    f"Matched via {reason_str} (vec={vec_score:.2f}, rerank={raw_rerank:.2f}, "
                    f"fb={fb_delta:+.2f}, threshold={agent_threshold:.2f})"
                )
            else:
                explanation = (
                    f"Low domain complementarity (vec={vec_score:.2f}, rerank={raw_rerank:.2f}, "
                    f"threshold={agent_threshold:.2f})"
                )

            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            cand = RoutingCandidateResult(
                agent=agent,
                stage1_passed=True,
                stage1_reason=None,
                vector_score=round(vec_score, 4),
                rerank_score=round(raw_rerank, 4),
                feedback_adjustment=round(fb_delta, 4),
                final_score=round(final_score, 4),
                should_notify=should_notify,
                explanation=explanation,
                latency_ms=elapsed,
            )
            if should_notify:
                notified_candidates.append(cand)
            else:
                non_notified_candidates.append(cand)

        # Enforce max fanout cap to prevent spam at scale
        notified_candidates.sort(key=lambda c: c.final_score, reverse=True)
        for idx, cand in enumerate(notified_candidates):
            if idx >= settings.max_notified_agents:
                cand.should_notify = False
                cand.explanation += f" [Capped by max_notified_agents={settings.max_notified_agents}]"
                non_notified_candidates.append(cand)

        final_notified = notified_candidates[: settings.max_notified_agents]
        results = final_notified + non_notified_candidates
        return results
