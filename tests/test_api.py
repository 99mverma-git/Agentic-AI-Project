"""API tests: HTTP status codes and response shapes."""

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.state import RouteDecision, TicketDraft
from fakes import ScriptedLLM


@pytest.fixture
def client(make_service):
    def _client(llm):
        app.state.service = make_service(llm)
        return TestClient(app)
    yield _client
    app.state.service = None


def test_health(client):
    assert client(ScriptedLLM()).get("/health").json() == {"status": "ok"}


def test_unknown_customer_is_404(client):
    r = client(ScriptedLLM()).post("/chat", json={"customer_id": "X999", "message": "hi"})
    assert r.status_code == 404


def test_empty_message_is_rejected(client):
    r = client(ScriptedLLM()).post("/chat", json={"customer_id": "C1001", "message": ""})
    assert r.status_code == 422


def test_ticket_flow_over_http(client):
    c = client(ScriptedLLM(structured=[
        RouteDecision(route="ticket", reason="asked"),
        TicketDraft(category="network", priority="P3", summary="Slow data in Sector 62.")]))

    r = c.post("/chat", json={"customer_id": "C1001", "message": "Raise a complaint"})
    assert r.json()["status"] == "awaiting_approval"

    assert c.post("/chat", json={"customer_id": "C1001", "message": "hi"}).status_code == 409

    r = c.post("/chat/approve", json={"customer_id": "C1001", "approved": True})
    assert r.status_code == 200 and r.json()["ticket_id"] == 1
    assert c.get("/tickets", params={"customer_id": "C1001"}).json()[0]["priority"] == "P3"


def test_llm_failure_is_502(client):
    c = client(ScriptedLLM(structured=[RouteDecision(route="billing", reason="x")], replies=[]))
    r = c.post("/chat", json={"customer_id": "C1001", "message": "my bill?"})
    assert r.status_code == 502


def test_web_ui_is_served(client):
    c = client(ScriptedLLM())
    page = c.get("/")
    assert page.status_code == 200 and "TelcoOne" in page.text
    for asset in ("/static/app.js", "/static/style.css"):
        assert asset in page.text and c.get(asset).status_code == 200


def test_account_shows_only_that_customer(client):
    c = client(ScriptedLLM())
    data = c.get("/account", params={"customer_id": "C1001"}).json()
    assert data["customer"]["name"] == "Aarav Sharma"
    assert [b["month"] for b in data["bills"]] == ["2026-11", "2026-10"]
    assert {b["customer_id"] for b in data["bills"]} == {"C1001"}
    assert data["outages"][0]["area"] == "Sector 62"
    assert c.get("/account", params={"customer_id": "X999"}).status_code == 404
    assert [x["customer_id"] for x in c.get("/customers").json()] == ["C1001", "C1002", "C1003"]


def test_pending_ticket_can_be_reloaded(client):
    c = client(ScriptedLLM(structured=[
        RouteDecision(route="ticket", reason="asked"),
        TicketDraft(category="network", priority="P3", summary="Slow data in Sector 62.")]))
    who = {"customer_id": "C1001", "session_id": "s1"}
    assert c.get("/chat/pending", params=who).json() == {"ticket": None}

    c.post("/chat", json={**who, "message": "Raise a complaint"})
    assert c.get("/chat/pending", params=who).json()["ticket"]["priority"] == "P3"

    c.post("/chat/approve", json={**who, "approved": False})
    assert c.get("/chat/pending", params=who).json() == {"ticket": None}
