import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from faceguard.core.events import Event  # noqa: E402
from server.app import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    app = create_app(f"sqlite:///{tmp_path / 'test.db'}")
    with TestClient(app) as c:
        yield c


def make_event(decision="GRANTED", **kw):
    return Event(device_id="door-01", decision=decision, s_liveness=0.9, s_identity=0.8, **kw)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_post_then_get_events(client):
    event = make_event(user_id="u001", latency_ms={"detect": 1.5})
    r = client.post("/events", json=event.model_dump(mode="json"))
    assert r.status_code == 201

    page = client.get("/events").json()
    assert page["total"] == 1
    stored = Event.model_validate(page["items"][0])
    assert stored.event_id == event.event_id
    assert stored.user_id == "u001" and stored.latency_ms == {"detect": 1.5}
    assert stored.timestamp == event.timestamp


def test_post_same_event_id_is_idempotent(client):
    payload = make_event().model_dump(mode="json")
    assert client.post("/events", json=payload).status_code == 201
    assert client.post("/events", json=payload).status_code == 200
    assert client.get("/events").json()["total"] == 1


def test_filter_and_pagination(client):
    for decision in ["GRANTED", "DENIED_SPOOF", "DENIED_SPOOF", "REVIEW"]:
        client.post("/events", json=make_event(decision).model_dump(mode="json"))
    assert client.get("/events", params={"decision": "DENIED_SPOOF"}).json()["total"] == 2
    page = client.get("/events", params={"limit": 3, "offset": 2}).json()
    assert page["total"] == 4 and len(page["items"]) == 2
    future = "2999-01-01T00:00:00Z"
    assert client.get("/events", params={"since": future}).json()["total"] == 0
    assert client.get("/events", params={"until": future}).json()["total"] == 4
    assert client.get("/events", params={"decision": "BOGUS"}).status_code == 422


def test_users(client):
    body = {"user_id": "u001", "name": "An"}
    assert client.post("/users", json=body).status_code == 201
    assert client.post("/users", json=body).status_code == 409
    assert [u["user_id"] for u in client.get("/users").json()] == ["u001"]
    assert client.post("/users/u001/faces").status_code == 501
