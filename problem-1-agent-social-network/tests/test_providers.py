import httpx
import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.rank import rerank


def test_provider_scores_by_index(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY","test")
    agents = [dict(id=i,industry_category="payments",interest_manifesto="offers") for i in range(2)]
    results = [dict(index=1,relevance_score=.91),dict(index=0,relevance_score=.06)]
    def respond(url, **kwargs):
        assert len(kwargs["json"]["documents"]) == 2
        return httpx.Response(200,request=httpx.Request("POST",url),json={"results":results})
    monkeypatch.setattr(httpx,"post",respond)
    assert rerank("cashback",agents,{}) == {0:.06,1:.91}
    results.pop()
    with pytest.raises(ValueError):
        rerank("cashback",agents,{})


def test_seed_redaction(tmp_path):
    with TestClient(create_app(str(tmp_path/"test.db"))) as client:
        r = client.post("/api/v1/demo/seed")
        assert r.status_code == 200
        assert "webhook_secret" not in r.text and "api_key_hash" not in r.text
