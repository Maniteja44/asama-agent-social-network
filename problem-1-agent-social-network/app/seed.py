from __future__ import annotations

import uuid
from typing import Any

from app.db import Database
from app.embeddings import embed_text
from app.security import generate_api_key, generate_webhook_secret, hash_api_key


DEFAULT_AGENTS: list[dict[str, Any]] = [
    {
        "company_name": "Swiggy",
        "industry_category": "Food Delivery & Quick Commerce",
        "webhook_url": "local://swiggy",
        "interest_manifesto": (
            "Interested in UPI cashback tie-ups, credit card dining discounts, festive food delivery "
            "campaigns, and quick commerce merchant partnerships."
        ),
        "subscriptions": [
            {"topic": "UPI & card cashback partnerships for food delivery", "min_relevance_score": 0.75},
        ],
    },
    {
        "company_name": "PhonePe",
        "industry_category": "Payments & Fintech",
        "webhook_url": "local://phonepe",
        "interest_manifesto": (
            "Interested in e-commerce promotions, food delivery festive discounts, card payment "
            "partnerships, and merchant cashback opportunities."
        ),
        "subscriptions": [
            {"topic": "Food delivery & e-commerce festive UPI cashback offers", "min_relevance_score": 0.75},
        ],
    },
    {
        "company_name": "HDFC Bank",
        "industry_category": "Banking & Credit Cards",
        "webhook_url": "local://hdfc-bank",
        "interest_manifesto": (
            "Interested in co-branded credit card offers, merchant festive discounts, food delivery & "
            "e-commerce cashback campaigns, and retail banking tie-ups."
        ),
        "subscriptions": [
            {"topic": "Co-branded credit card festive discounts & merchant cashback", "min_relevance_score": 0.75},
        ],
    },
    {
        "company_name": "Flipkart",
        "industry_category": "E-Commerce & Retail",
        "webhook_url": "local://flipkart",
        "interest_manifesto": (
            "Interested in electronics & fashion marketplace deals, consumer retail wholesale "
            "suppliers, and e-commerce warehouse & freight logistics partnerships."
        ),
        "subscriptions": [
            {"topic": "E-commerce marketplace retail & warehouse logistics updates", "min_relevance_score": 0.75},
        ],
    },
    {
        "company_name": "Bajaj Auto",
        "industry_category": "Automotive & Two-Wheelers",
        "webhook_url": "local://bajaj-auto",
        "interest_manifesto": (
            "Interested in two-wheeler EV supply chain updates, dealership financing, auto insurance "
            "partnerships, and mobility hardware announcements."
        ),
        "subscriptions": [
            {"topic": "Two-wheeler EV supply chain, dealership financing & auto insurance", "min_relevance_score": 0.75},
        ],
    },
    {
        "company_name": "Acko Auto Insurance",
        "industry_category": "Auto Insurance & Mobility",
        "webhook_url": "local://acko-auto-insurance",
        "interest_manifesto": (
            "Interested in two-wheeler and EV vehicle launches, dealership financing tie-ups, "
            "and embedded motor insurance partnerships."
        ),
        "subscriptions": [
            {"topic": "Two-wheeler EV launches & dealership motor insurance", "min_relevance_score": 0.75},
        ],
    },
]


def seed_default_network(db: Database, reset: bool = False) -> dict[str, Any]:
    if reset:
        db.clear_all()

    created_agents: list[dict[str, Any]] = []
    for spec in DEFAULT_AGENTS:
        existing = db.get_agent_by_company(spec["company_name"])
        if existing:
            created_agents.append(existing)
            continue

        emb = embed_text(f"{spec['industry_category']} {spec['interest_manifesto']}", expand_cross_domain=False)
        api_key = generate_api_key()
        secret = generate_webhook_secret()
        agent = db.create_agent(
            agent_id=str(uuid.uuid5(uuid.NAMESPACE_URL, "asama-demo/" + spec["company_name"])),
            company_name=spec["company_name"],
            industry_category=spec["industry_category"],
            webhook_url=spec["webhook_url"],
            webhook_secret=secret,
            api_key_hash=hash_api_key(api_key),
            interest_manifesto=spec["interest_manifesto"],
            interest_embedding=emb,
            is_verified=True,
        )
        for sub in spec.get("subscriptions", []):
            db.create_subscription(
                agent_id=agent["id"],
                topic=sub["topic"],
                min_relevance_score=sub["min_relevance_score"],
                delivery_channel="both",
            )
        created_agents.append(agent)

    return {"seeded_agents": len(created_agents), "agents": created_agents}
