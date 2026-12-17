from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import inference_api, tracks_api
from app.streaming.manager import StreamManager


@pytest.fixture()
def api(monkeypatch):
    manager = StreamManager()
    monkeypatch.setattr(tracks_api, "stream_manager", manager)
    monkeypatch.setattr(inference_api, "stream_manager", manager)
    app = FastAPI()
    app.include_router(tracks_api.tracks_router)
    app.include_router(inference_api.inference_router)
    with TestClient(app) as client:
        yield client, manager


def test_reset_restarts_sessions_and_emits_reset(api, monkeypatch):
    client, manager = api
    restart = Mock()
    monkeypatch.setattr(manager._worker, "restart", restart)
    manager._captures = {"cam-a": object()}

    response = client.post("/api/tracks/reset")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    restart.assert_called_once_with()
    assert manager.drain_tracker_events("cam-a") == [
        {"type": "tracker_reset", "camera_id": "cam-a", "reason": "manual_reset"}
    ]


def test_tracker_get_and_put_switch_between_the_two_ways(api):
    client, _ = api
    current = client.get("/api/tracker")
    assert current.json() == {
        "name": "samurai",
        "available": ["samurai", "detector"],
        "capabilities": {"concept_prompt": False},
        "ready": True,
    }
    response = client.put("/api/tracker", json={"name": "samurai"})
    assert response.status_code == 200 and response.json() == current.json()
    assert client.put("/api/tracker", json={"name": "detector"}).json()["name"] == "detector"
    assert client.get("/api/tracker").json()["name"] == "detector"


def test_tracker_put_rejects_unavailable_or_extra_fields(api):
    client, _ = api
    assert client.put("/api/tracker", json={"name": "motip"}).status_code == 400
    assert client.put("/api/tracker", json={"name": "samurai", "prompt": "car"}).status_code == 422


def test_inference_config_rejects_removed_tracker_before_applying_changes(api):
    client, _ = api
    response = client.put("/api/inference/config", json={"model": "sam3", "enabled": False})
    assert response.status_code == 400
    status = client.get("/api/inference/config").json()
    assert status["enabled"] and status["model"] == "samurai"
