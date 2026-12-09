from contextlib import closing

import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database import get_db
from app.main import app
from app.models import IpCam

TRIANGLE = {"points": [[0, 0], [1, 0], [0, 1]]}
SQUARE = {"points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]}


@pytest.fixture()
def client(alembic_cfg, monkeypatch):
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "head")
    with Session(engine) as db:
        db.add_all([IpCam(id=i, name=f"camera-{i}", rtsp_url=f"rtsp://camera/{i}") for i in (1, 2)])
        db.commit()

    def test_session():
        with Session(engine) as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, get_db, test_session)
    monkeypatch.setattr("app.ipcam.remove_stream", lambda key: True)
    with closing(TestClient(app)) as client:
        yield client


def test_camera_zone_can_be_created_replaced_and_cleared_independently(client):
    first, second = "/api/ipcams/1/zone", "/api/ipcams/2/zone"
    empty = client.get(first)
    assert empty.status_code == 200 and empty.json() is None

    saved = client.put(first, json=TRIANGLE)
    assert saved.status_code == 200 and saved.json() == TRIANGLE
    assert client.get(first).json() == TRIANGLE
    assert client.get(second).json() is None

    assert client.put(second, json=TRIANGLE).status_code == 200
    assert client.put(first, json=SQUARE).json() == SQUARE
    assert client.get(first).json() == SQUARE
    assert client.delete(first).status_code == 204
    assert client.delete(first).status_code == 204
    assert client.get(first).json() is None
    assert client.get(second).json() == TRIANGLE


@pytest.mark.parametrize("points", [
    [], [[0, 0], [1, 1]],
    [[-0.01, 0], [1, 0], [0, 1]], [[0, 0], [1, 1.01], [0, 1]],
    [[0], [1, 0], [0, 1]], [[0, 0, 0], [1, 0], [0, 1]],
    [[True, 0], [1, 0], [0, 1]],
])
def test_invalid_points_leave_saved_zone_intact(client, points):
    url = "/api/ipcams/1/zone"
    assert client.put(url, json=TRIANGLE).status_code == 200
    assert client.put(url, json={"points": points}).status_code == 422
    assert client.get(url).json() == TRIANGLE


def test_unknown_camera_returns_404_for_all_zone_operations(client):
    url = "/api/ipcams/99/zone"
    assert client.get(url).status_code == 404
    assert client.put(url, json=TRIANGLE).status_code == 404
    assert client.delete(url).status_code == 404


def test_coordinate_exceeding_float_range_returns_422(client):
    response = client.put(
        "/api/ipcams/1/zone",
        content='{"points": [[0, 0], [1e400, 0], [0, 1]]}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_deleting_camera_discards_its_zone_even_if_id_is_reused(client, alembic_cfg):
    url = "/api/ipcams/1/zone"
    assert client.put(url, json=TRIANGLE).status_code == 200
    assert client.delete("/api/ipcams/1").status_code == 204
    assert client.get(url).status_code == 404

    _, engine = alembic_cfg
    with Session(engine) as db:
        db.add(IpCam(id=1, name="replacement", rtsp_url="rtsp://camera/new"))
        db.commit()
    response = client.get(url)
    assert response.status_code == 200 and response.json() is None
