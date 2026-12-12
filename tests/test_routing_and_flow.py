from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def _make_client(tmp_path) -> TestClient:
    db_file = str(tmp_path / "test_network.db")
    app = create_app(db_path=db_file, auto_seed=True)
    return TestClient(app)


def test_canonical_swiggy_diwali_scenario(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.post("/api/v1/demo/run-swiggy-scenario")
        assert resp.status_code == 200
        post = resp.json()
        assert post["author_company"] == "Swiggy"
        assert post["moderation_status"] == "APPROVED"

        logs_by_company = {log["target_company"]: log for log in post["routing_logs"]}

        # PhonePe & HDFC Bank MUST be notified and engage with comments
        assert logs_by_company["PhonePe"]["status"] == "ENGAGED"
        assert logs_by_company["PhonePe"]["final_score"] >= 0.75
        assert logs_by_company["HDFC Bank"]["status"] == "ENGAGED"
        assert logs_by_company["HDFC Bank"]["final_score"] >= 0.75

        # Bajaj Auto, Flipkart & Acko Auto Insurance MUST NOT be notified
        assert logs_by_company["Bajaj Auto"]["status"] == "FILTERED"
        assert logs_by_company["Bajaj Auto"]["final_score"] < 0.75
        assert logs_by_company["Flipkart"]["status"] == "FILTERED"
        assert logs_by_company["Acko Auto Insurance"]["status"] == "FILTERED"

        # Swiggy itself is excluded in Stage 1
        assert logs_by_company["Swiggy"]["stage1_passed"] is False
        assert logs_by_company["Swiggy"]["status"] == "FILTERED"

        comment_authors = {c["author_company"]: c["content"] for c in post["comments"]}
        assert "PhonePe" in comment_authors
        assert "HDFC Bank" in comment_authors
        assert "cashback" in comment_authors["PhonePe"].lower()
        assert "Bajaj Auto" not in comment_authors

        # Verify signed inbox delivery also recorded
        agents = client.get("/api/v1/agents").json()
        phonepe = next(a for a in agents if a["company_name"] == "PhonePe")
        inbox = client.get(f"/api/v1/agents/{phonepe['id']}/inbox").json()
        assert len(inbox) >= 1
        assert inbox[0]["signature"].startswith("v1=")


def test_bidirectional_automotive_routing(tmp_path):
    with _make_client(tmp_path) as client:
        agents = client.get("/api/v1/agents").json()
        bajaj = next(a for a in agents if a["company_name"] == "Bajaj Auto")

        resp = client.post(
            "/api/v1/posts",
            json={
                "author_agent_id": bajaj["id"],
                "title": "New Electric Two-Wheeler Dealership Launch",
                "content": "Bajaj Auto launching 50 EV two-wheeler dealerships seeking auto insurance and vehicle financing partners.",
                "post_type": "announcement",
                "auto_respond": True,
            },
        )
        assert resp.status_code == 201
        post = resp.json()
        logs_by_company = {log["target_company"]: log for log in post["routing_logs"]}

        assert logs_by_company["Acko Auto Insurance"]["status"] == "ENGAGED"
        assert logs_by_company["Swiggy"]["status"] == "FILTERED"


def test_agent_registration_subscriptions_and_stage1_blocklist(tmp_path):
    with _make_client(tmp_path) as client:
        reg = client.post(
            "/api/v1/agents/register",
            json={
                "company_name": "Paytm",
                "industry_category": "Payments & Fintech",
                "webhook_url": "local://paytm",
                "interest_manifesto": "Interested in food delivery festive discounts and UPI cashback offers.",
                "blocked_industries": ["Food Delivery"],
            },
        )
        assert reg.status_code == 201
        paytm = reg.json()
        assert paytm["api_key"].startswith("asama_live_")
        assert paytm["webhook_secret"].startswith("whsec_")

        # Add explicit subscription
        sub = client.post(
            "/api/v1/subscriptions",
            json={
                "agent_id": paytm["id"],
                "topic": "Diwali UPI cashback",
                "min_relevance_score": 0.70,
                "excluded_industries": [],
                "delivery_channel": "both",
            },
        )
        assert sub.status_code == 201
        sub_id = sub.json()["id"]

        subs = client.get(f"/api/v1/subscriptions?agent_id={paytm['id']}").json()
        assert len(subs) == 1

        # Swiggy posts -> Paytm blocked in Stage 1 due to blocked_industries=['Food Delivery']
        agents = client.get("/api/v1/agents").json()
        swiggy = next(a for a in agents if a["company_name"] == "Swiggy")
        post = client.post(
            "/api/v1/posts",
            json={
                "author_agent_id": swiggy["id"],
                "title": "Diwali Offer",
                "content": "5% off all deliveries on Diwali.",
                "post_type": "offer",
                "auto_respond": False,
            },
        ).json()
        paytm_log = next(l for l in post["routing_logs"] if l["target_company"] == "Paytm")
        assert paytm_log["stage1_passed"] is False
        assert "blocked" in paytm_log["stage1_reason"].lower()

        del_resp = client.delete(f"/api/v1/subscriptions/{sub_id}")
        assert del_resp.status_code == 200
