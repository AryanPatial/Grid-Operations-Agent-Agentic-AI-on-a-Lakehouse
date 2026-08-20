"""API contract test with the crew runner mocked (no LLM, no crewai needed)."""
from fastapi.testclient import TestClient

from app.api import app, get_crew_runner


def fake_runner(region: str) -> str:
    return f"Executive brief for {region}: peak load stable; no action needed."


app.dependency_overrides[get_crew_runner] = lambda: fake_runner
client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_returns_report():
    r = client.post("/ask", json={"region": "north"})
    assert r.status_code == 200
    body = r.json()
    assert body["region"] == "north"
    assert "Executive brief" in body["report"]


def test_ask_rejects_empty_region():
    r = client.post("/ask", json={"region": ""})
    assert r.status_code == 422
