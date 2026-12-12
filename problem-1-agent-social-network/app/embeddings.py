from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from app.config import settings

# Semantic vertical & intent concept lexicon (each maps to dedicated embedding dimensions)
CONCEPT_LEXICON: dict[str, tuple[str, ...]] = {
    "food_delivery": (
        "swiggy", "zomato", "food", "delivery", "deliveries", "restaurant", "meal",
        "dining", "quick commerce", "groceries", "instamart", "blinkit", "kitchen",
    ),
    "ecommerce_retail": (
        "flipkart", "amazon", "ecommerce", "e-commerce", "shopping", "retail",
        "order", "orders", "cart", "checkout", "marketplace", "electronics", "fashion",
    ),
    "payments_upi": (
        "phonepe", "paytm", "gpay", "razorpay", "upi", "payment", "payments",
        "wallet", "cashback", "merchant", "checkout", "pay", "transaction", "fintech",
    ),
    "banking_cards": (
        "hdfc", "icici", "sbi", "axis", "bank", "banking", "card", "cards",
        "credit card", "debit card", "emi", "reward points", "co-branded", "finance",
    ),
    "festive_promo": (
        "diwali", "holi", "festive", "festival", "discount", "discounts", "off",
        "offer", "offers", "promo", "promotion", "promotions", "deal", "deals",
        "coupon", "sale", "cashback", "campaign",
    ),
    "automotive_mobility": (
        "bajaj", "auto", "automotive", "two-wheeler", "two wheeler", "scooter",
        "motorcycle", "bike", "ev", "electric vehicle", "chassis", "dealership",
        "mobility", "spare parts", "manufacturing", "hardware",
    ),
    "auto_finance_insurance": (
        "auto insurance", "vehicle loan", "dealership financing", "motor insurance",
    ),
    "travel_hospitality": (
        "flight", "flights", "hotel", "hotels", "travel", "booking", "airline",
        "indigo", "makemytrip", "airport", "vacation", "cab",
    ),
    "cloud_ai_saas": (
        "ai", "llm", "cloud", "api", "saas", "software", "enterprise", "analytics",
        "security", "automation", "developer",
    ),
    "logistics_supply": (
        "supply chain", "warehouse", "freight", "fleet", "shipping", "logistics",
        "cargo",
    ),
}

# Cross-domain partnership affinity matrix:
# When source concept S appears in a post/offer, it weakly activates complementary target concepts T.
CROSS_DOMAIN_AFFINITY: dict[str, dict[str, float]] = {
    "food_delivery": {"payments_upi": 0.65, "banking_cards": 0.60, "festive_promo": 0.45},
    "ecommerce_retail": {"payments_upi": 0.65, "banking_cards": 0.65, "logistics_supply": 0.40, "festive_promo": 0.45},
    "festive_promo": {"payments_upi": 0.55, "banking_cards": 0.55, "ecommerce_retail": 0.35, "food_delivery": 0.30},
    "travel_hospitality": {"payments_upi": 0.55, "banking_cards": 0.60, "festive_promo": 0.35},
    "payments_upi": {"ecommerce_retail": 0.50, "food_delivery": 0.45, "banking_cards": 0.50},
    "banking_cards": {"ecommerce_retail": 0.50, "food_delivery": 0.45, "payments_upi": 0.50},
    "automotive_mobility": {"auto_finance_insurance": 0.70, "logistics_supply": 0.35},
}

CONCEPT_NAMES = list(CONCEPT_LEXICON.keys())
CONCEPT_BLOCK_SIZE = 8  # Reserve first 80 dims for explicit + cross-domain concepts; rest for lexical n-grams


def normalize_vector(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return [float(v / norm) for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def add_vectors(a: Sequence[float], b: Sequence[float], weight_b: float = 1.0) -> list[float]:
    return [float(x + weight_b * y) for x, y in zip(a, b)]


def extract_concept_scores(text: str) -> dict[str, float]:
    low = text.lower()
    scores: dict[str, float] = {}
    for concept, keywords in CONCEPT_LEXICON.items():
        hits = 0.0
        for kw in keywords:
            if " " in kw:
                if kw in low:
                    hits += 1.4
            else:
                if re.search(rf"\b{re.escape(kw)}\b", low):
                    hits += 1.0
        if hits > 0:
            scores[concept] = min(1.0, hits / 2.2)
    return scores


def _hash_feature_index(feature: str, start: int, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    idx = start + (val % (dim - start))
    return idx, sign


def embed_text(text: str, expand_cross_domain: bool = True) -> list[float]:
    """
    Generates a 256-dim L2-normalized semantic vector.
    Combines:
      1. Domain-concept axes (including cross-domain partnership projections when embedding posts)
      2. Word unigram/bigram + character trigram hashed features
    """
    dim = settings.embedding_dim
    if dim == 384:
        from app.neural import encode
        return encode(text)
    if dim == 1536:
        import httpx
        import math
        if not settings.openai_api_key:
            raise RuntimeError("OpenAI embeddings require OPENAI_API_KEY")
        response = httpx.post("https://api.openai.com/v1/embeddings", timeout=10,
            headers={"Authorization": "Bearer " + settings.openai_api_key},
            json={"model":"text-embedding-3-small","input":text,"dimensions":dim})
        response.raise_for_status()
        vector = response.json()["data"][0]["embedding"]
        if len(vector) != dim or not all(math.isfinite(v) for v in vector):
            raise ValueError("Invalid embedding")
        return vector
    vec = [0.0] * dim

    # 1. Domain concept features (dims 0 .. CONCEPT_BLOCK_SIZE * len(CONCEPT_NAMES) - 1)
    concepts = extract_concept_scores(text)
    expanded = dict(concepts)
    if expand_cross_domain:
        for src, score in concepts.items():
            for tgt, weight in CROSS_DOMAIN_AFFINITY.get(src, {}).items():
                expanded[tgt] = max(expanded.get(tgt, 0.0), score * weight)

    for idx, cname in enumerate(CONCEPT_NAMES):
        val = expanded.get(cname, 0.0)
        if val > 0.0:
            base = idx * CONCEPT_BLOCK_SIZE
            for offset in range(CONCEPT_BLOCK_SIZE):
                vec[base + offset] += val * 1.6

    # 2. Lexical word + bigram + char-trigram features
    lexical_start = len(CONCEPT_NAMES) * CONCEPT_BLOCK_SIZE
    tokens = re.findall(r"[a-z0-9₹%]+", text.lower())
    for tok in tokens:
        idx, sign = _hash_feature_index(f"w:{tok}", lexical_start, dim)
        vec[idx] += sign * 0.8
    for i in range(len(tokens) - 1):
        idx, sign = _hash_feature_index(f"bg:{tokens[i]}_{tokens[i+1]}", lexical_start, dim)
        vec[idx] += sign * 0.9
    for tok in tokens:
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                idx, sign = _hash_feature_index(f"cg:{tok[j:j+3]}", lexical_start, dim)
                vec[idx] += sign * 0.25

    return normalize_vector(vec)
