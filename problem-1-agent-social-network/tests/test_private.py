import os
import pytest
from fastapi.testclient import TestClient
from app.config import settings
from app.main import create_app


def test_private_access(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,"require_api_key_for_write",True)
    with TestClient(create_app(str(tmp_path/"access.db"))) as client:
        api = "/api/v1"
        assert client.post(api+"/demo/seed?reset=true").status_code==403
        a = client.post(api+"/agents/register",json=dict(company_name="Test Owner",
            industry_category="food",webhook_url="local://owner",interest_manifesto="food delivery")).json()
        key = {"X-Agent-Api-Key":a["api_key"]}
        inbox = api+"/agents/"+a["id"]+"/inbox"
        assert client.get(inbox).status_code==401
        assert client.get(inbox,headers=key).status_code==200
        sub = dict(agent_id=a["id"],topic="food delivery")
        url = api+"/subscriptions"
        assert client.post(url,json=sub).status_code==401
        created = client.post(url,json=sub,headers=key).json()
        assert client.delete(url+"/"+created["id"]).status_code==401
        assert client.delete(url+"/"+created["id"],headers=key).status_code==200
        assert client.patch(api+"/agents/"+a["id"],headers=key,json={"trust_score":1}).status_code==403


@pytest.mark.skipif(not os.getenv("TEST_MINILM"),reason="requires verified MiniLM weights")
def test_neural(tmp_path):
    with TestClient(create_app(str(tmp_path/"model.db"))) as client:
        r=client.post("/api/v1/demo/run-swiggy-scenario?neural=true")
        assert r.status_code==200
        rows=r.json()["routing_logs"]
        assert {l["target_company"] for l in rows if l["status"]=="ENGAGED"} == {"HDFC Bank","PhonePe"}
        assert any("MiniLM" in l["explanation"] for l in rows)
