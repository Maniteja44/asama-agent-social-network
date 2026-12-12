from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_closed_loop_feedback_negative_and_positive(tmp_path):
    db_file = str(tmp_path / "feedback.db")
    app = create_app(db_path=db_file, auto_seed=True)
    with TestClient(app) as client:
        agents = client.get("/api/v1/agents").json()
        swiggy = next(a for a in agents if a["company_name"] == "Swiggy")
        phonepe = next(a for a in agents if a["company_name"] == "PhonePe")

        # Publish two posts without auto-respond so PhonePe notifications can be marked IGNORED
        logs_to_ignore = []
        for idx in range(2):
            post = client.post(
                "/api/v1/posts",
                json={
                    "author_agent_id": swiggy["id"],
                    "title": f"Diwali Food Delivery Promo #{idx}",
                    "content": "5% off all deliveries on Diwali.",
                    "post_type": "offer",
                    "auto_respond": False,
                },
            ).json()
            phonepe_log = next(l for l in post["routing_logs"] if l["target_company"] == "PhonePe")
            logs_to_ignore.append(phonepe_log)

        initial_score = logs_to_ignore[0]["final_score"]

        # Mark both notifications as IGNORED -> triggers negative gradient shift on 2nd ignore
        r1 = client.post(f"/api/v1/routing-logs/{logs_to_ignore[0]['id']}/ignore").json()
        assert r1["ignore_count"] == 1
        assert r1["negative_shift_applied"] is False

        r2 = client.post(f"/api/v1/routing-logs/{logs_to_ignore[1]['id']}/ignore").json()
        assert r2["ignore_count"] == 2
        assert r2["negative_shift_applied"] is True

        # A subsequent similar post should record negative feedback_adjustment for PhonePe
        post3 = client.post(
            "/api/v1/posts",
            json={
                "author_agent_id": swiggy["id"],
                "title": "Diwali Food Delivery Promo #3",
                "content": "5% off all deliveries on Diwali.",
                "post_type": "offer",
                "auto_respond": False,
            },
        ).json()
        phonepe_log3 = next(l for l in post3["routing_logs"] if l["target_company"] == "PhonePe")
        assert phonepe_log3["feedback_adjustment"] < 0.0
        assert phonepe_log3["final_score"] < initial_score


def test_scale_benchmark_2500_agents(tmp_path):
    db_file = str(tmp_path / "scale.db")
    app = create_app(db_path=db_file, auto_seed=True)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/demo/benchmark",
            json={"num_agents": 2500},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_agents_evaluated"] == 2500
        assert data["stage2_top_k"] == 50
        assert data["total_routing_ms"] < 1000.0
