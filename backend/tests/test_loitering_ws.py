from contextlib import closing

import numpy as np
import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import database, ipcam, zone_api
from app.inference import FrameRequest
from app.main import app
from app.models import IpCam
from app.streaming.manager import StreamManager
from app.tracking.base import Track
from app.tracking.runner import TrackerRunner

FULL_ZONE = {"points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
EPOCH = 1_700_000_000


class FakeTracker:
    name = "samurai"
    device = "cpu"

    def __init__(self, config):
        pass

    def create_session(self, camera_id, config):
        return self

    def update(self, frame, ts):
        return [Track(7, (2, 2, 6, 6), None, 0.9, False)]

    def close(self):
        pass


@pytest.fixture
def tracking(alembic_cfg, monkeypatch):
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "head")
    sessions = sessionmaker(engine)
    with sessions.begin() as db:
        db.add(IpCam(id=1, name="north", stream_key="north", rtsp_url="rtsp://camera/north",
                     zone_points=FULL_ZONE["points"]))
        db.add(IpCam(id=2, name="south", stream_key="south", rtsp_url="rtsp://camera/south"))

    def test_session():
        with sessions() as db:
            yield db

    manager = StreamManager()
    manager._worker = TrackerRunner(adapter_factory=FakeTracker, device="cpu")
    manager._captures = {"ipcam-north": object(), "ipcam-south": object()}
    monkeypatch.setattr(manager, "start_capture", lambda source_id, url: True)
    monkeypatch.setattr(manager, "stop_capture", lambda source_id: None)
    monkeypatch.setattr(ipcam, "stream_manager", manager)
    monkeypatch.setattr(zone_api, "stream_manager", manager)
    monkeypatch.setattr(zone_api, "SessionLocal", sessions)
    monkeypatch.setattr(database, "SessionLocal", sessions)
    monkeypatch.setitem(app.dependency_overrides, database.get_db, test_session)
    monkeypatch.setenv("LOITER_SECONDS", "10")
    zone_api.restore_zones()
    manager._worker.start()
    try:
        with closing(TestClient(app)) as client:
            yield manager, client
    finally:
        manager._worker.stop()


def tracked_frame(manager, camera, seconds):
    source = f"ipcam-{camera}"
    timestamp = EPOCH + seconds
    assert manager._worker.submit(FrameRequest(source, np.zeros((12, 16, 3), np.uint8), timestamp))
    result = manager._worker.get_result(timeout=8)
    assert result is not None and result.source_id == source and result.timestamp == timestamp
    return result


def test_saved_zone_and_capture_time_reach_camera_websocket(tracking):
    manager, client = tracking
    manager._record_results([tracked_frame(manager, "north", 0), tracked_frame(manager, "south", 0)])
    with client.websocket_connect("/api/ipcams/south/ws") as south:
        assert south.receive_json()["loitering"] is None
    with client.websocket_connect("/api/ipcams/north/ws") as north:
        assert north.receive_json()["loitering"] == {
            "active": False, "started_at": None, "track_id": None, "dwell": {"7": 0},
        }
        manager._record_results([tracked_frame(manager, "north", 11.5)])
        packet = north.receive_json()
        assert packet["timestamp"] == EPOCH + 11.5
        assert packet["loitering"] == {
            "active": True, "started_at": EPOCH + 10, "track_id": 7, "dwell": {"7": 11.5},
        }


def test_put_and_delete_reset_only_that_camera_and_discard_old_results(tracking):
    manager, client = tracking
    url = "/api/ipcams/1/zone"
    assert client.put("/api/ipcams/2/zone", json=FULL_ZONE).status_code == 200
    manager._record_results([tracked_frame(manager, "north", 0), tracked_frame(manager, "south", 0)])
    old = tracked_frame(manager, "north", 11)
    assert old.loitering["active"]

    assert client.put(url, json=FULL_ZONE).status_code == 200  # identical points also restart dwell
    manager._record_results([old])
    assert manager.get_source_latest_tracks("ipcam-north") is None
    first = tracked_frame(manager, "north", 12)
    assert first.loitering == {"active": False, "started_at": None, "track_id": None, "dwell": {7: 0}}
    assert tracked_frame(manager, "south", 12).loitering["started_at"] == EPOCH + 10

    active = tracked_frame(manager, "north", 22)
    assert active.loitering["started_at"] == EPOCH + 22
    assert client.delete(url).status_code == 204
    manager._record_results([active])
    assert manager.get_source_latest_tracks("ipcam-north") is None
    manager._record_results([tracked_frame(manager, "north", 23)])
    with client.websocket_connect("/api/ipcams/north/ws") as north:
        assert north.receive_json()["loitering"] is None
    assert client.put(url, json=FULL_ZONE).status_code == 200
    assert tracked_frame(manager, "north", 24).loitering["dwell"] == {7: 0}
    far_corner = {"points": [[0.8, 0.8], [1, 0.8], [1, 1]]}
    assert client.put(url, json=far_corner).status_code == 200
    manager._record_results([tracked_frame(manager, "north", 35)])
    with client.websocket_connect("/api/ipcams/north/ws") as north:
        assert north.receive_json()["loitering"] == {
            "active": False, "started_at": None, "track_id": None, "dwell": {},
        }
