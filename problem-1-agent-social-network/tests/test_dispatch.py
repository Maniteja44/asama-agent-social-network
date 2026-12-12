import os
import time
import pytest
from fastapi.testclient import TestClient
from api.worker import app as worker
from app.dispatch import authorized, signature


def test_signed_dispatch():
    stamp = str(int(time.time()))
    token = signature("private", stamp)
    assert authorized("private",stamp,token)
    assert not authorized("different",stamp,token)
    assert not authorized("private","1",signature("private","1"))
    assert not authorized(None,stamp,token)
    with TestClient(worker) as c:
        assert c.post("/api/worker").status_code == 401
        assert c.get("/api/worker").json()["mode"] == "on-demand"


@pytest.mark.skipif(not os.getenv("ASAMA_TEST_PG"),reason="requires dedicated PostgreSQL")
def test_remote_worker(monkeypatch):
    from app.main import app
    from app.config import settings
    import httpx
    monkeypatch.setenv("VERCEL_ENV","production")
    monkeypatch.setenv("VERCEL_PROJECT_PRODUCTION_URL","test.vercel.app")
    monkeypatch.setenv("ASAMA_ON_DEMAND","1")
    calls = []
    async def post(self,url,headers):
        assert url == "https://test.vercel.app/api/worker"
        assert settings.database_url not in str(headers)
        with TestClient(worker) as w:
            result = w.post("/api/worker", headers=headers)
            calls.append(result.json())
            return result
    monkeypatch.setattr(httpx.AsyncClient,"post",post)
    with TestClient(app) as c:
        r = c.post("/api/v1/demo/run-swiggy-scenario?neural=true")
        assert r.status_code==200
        assert not r.json()["routing_logs"]
        assert calls and calls[0]["processed"] >= 2
        assert app.state.db.get_post(r.json()["id"])["comments"]
        receipt = c.get("/api/v1/posts/"+r.json()["id"]+"/processing").json()
        assert receipt["worker"]=="dedicated-function" and receipt["pending"]==0
        assert receipt["deliveries"]>0 and 0<receipt["routing_ms"]<=receipt["elapsed_ms"]
        assert 0 < receipt["request_to_route_ms"] <= receipt["request_to_delivery_ms"]
