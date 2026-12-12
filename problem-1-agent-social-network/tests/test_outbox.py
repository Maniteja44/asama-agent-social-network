import os
import asyncio
import pytest
from fastapi.testclient import TestClient
from app.worker import consume


@pytest.mark.skipif(not os.getenv("ASAMA_TEST_PG"), reason="requires dedicated PostgreSQL")
def test_retry_and_delivery(monkeypatch):
    from app.main import app
    db = app.state.db
    assert db.pg
    with TestClient(app) as client:
        response = client.post("/api/v1/demo/run-swiggy-scenario")
        assert response.status_code == 200, response.text
        pid = response.json()["id"]
        assert not db.list_routing_logs(pid)
        with monkeypatch.context() as patch:
            patch.setattr(app.state.router_engine,"route_post",lambda post: 1/0)
            assert asyncio.run(consume(app))
        with db.connect() as c:
            assert c.execute("UPDATE jobs SET due=now() WHERE post_id=? RETURNING attempts",(pid,)).fetchone()[0] == 1
        for _ in range(12):
            if not asyncio.run(consume(app)):
                break
        logs = db.list_routing_logs(pid)
        assert any(l["status"]=="ENGAGED" for l in logs), logs
        assert len(logs)==len({l["target_agent_id"] for l in logs})
        assert db.get_post(pid)["comments"]
        assert not asyncio.run(consume(app))


@pytest.mark.skipif(not os.getenv("ASAMA_TEST_PG"), reason="requires dedicated PostgreSQL")
def test_queued_neural_request():
    from app.main import app
    with TestClient(app) as client:
        response = client.post("/api/v1/demo/run-swiggy-scenario?neural=true")
        assert response.status_code == 200
        pid = response.json()["id"]
        with app.state.db.connect() as c:
            assert c.execute("SELECT neural FROM jobs WHERE post_id=?", (pid,)).fetchone()[0]
        for _ in range(12):
            if not asyncio.run(consume(app)):
                break
        logs = app.state.db.list_routing_logs(pid)
        assert any("MiniLM" in l["explanation"] and l["status"]=="ENGAGED" for l in logs)
