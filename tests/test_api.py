import os

from fastapi.testclient import TestClient

from runway_sentinel.api import app

client = TestClient(app)
SECRET = "test-secret-key-7f3a9c"


def test_health_and_scenarios():
    assert client.get("/api/health").json()["ok"]
    ids = {s["id"] for s in client.get("/api/scenarios").json()}
    assert "late_whale" in ids


def test_frontend_served():
    r = client.get("/")
    assert r.status_code == 200 and "Runway Sentinel" in r.text


def test_full_run_offline():
    r = client.post("/api/runs", json={"scenario": "late_whale", "provider": "offline"})
    assert r.status_code == 200
    run = r.json()
    assert run["pending_approval"]["type"] == "approve_cash_plan"
    assert run["risk"]["breach_week"] == 3
    r = client.post(f"/api/runs/{run['run_id']}/approval",
                    json={"decision": "approve", "approver": "CEO", "provider": "offline"})
    done = r.json()
    assert done["status"] == "done" and done["pending_approval"] is None and done["brief"]
    assert client.post(f"/api/runs/{run['run_id']}/approval",
                       json={"decision": "approve", "provider": "offline"}).status_code == 409


def test_gemini_requires_client_key():
    r = client.post("/api/runs", json={"scenario": "late_whale", "provider": "gemini"})
    assert r.status_code == 400 and "X-LLM-API-Key" in r.json()["detail"]


def test_unknown_scenario_and_run():
    assert client.post("/api/runs", json={"scenario": "nope", "provider": "offline"}).status_code == 404
    assert client.get("/api/runs/doesnotexist").status_code == 404


def test_client_key_never_persisted(monkeypatch):
    """A key sent by the client must not end up in run state or the checkpoint DB."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import runway_sentinel.api as api_mod

    seen = []

    def fake_make_llm(choice, key):
        seen.append(key)
        return FakeListChatModel(responses=["ok"] * 5)

    monkeypatch.setattr(api_mod, "make_llm", fake_make_llm)
    r = client.post("/api/runs", json={"scenario": "ap_cluster", "provider": "gemini"},
                    headers={"X-LLM-API-Key": SECRET})
    assert r.status_code == 200 and seen == [SECRET]
    assert SECRET not in r.text
    with open(os.environ["CHECKPOINT_DB"], "rb") as f:
        assert SECRET.encode() not in f.read()
