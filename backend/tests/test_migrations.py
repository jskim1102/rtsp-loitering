"""alembic 마이그레이션 테스트 — 임시 DB 에 적용해 컬럼과 기존 행이 어떻게 되는지 본다."""

from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text


def test_upgrade_adds_codec_column_with_existing_cameras_unknown(alembic_cfg):
    """기존 카메라는 코덱을 모르는 상태(NULL)로 남는다 — 재등록 때 판별해 채운다."""
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "f7c2a9d3e1b4")
    with engine.begin() as con:
        con.execute(text("INSERT INTO ip_cams (name, rtsp_url, stream_key) VALUES ('a', 'rtsp://x/1', 'ipcam-a')"))

    command.upgrade(cfg, "head")

    with engine.connect() as con:
        assert con.execute(text("SELECT stream_key, codec FROM ip_cams")).all() == [("ipcam-a", None)]


def test_downgrade_removes_codec_column(alembic_cfg):
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "7927ae6eadfb")

    command.downgrade(cfg, "f7c2a9d3e1b4")

    assert "codec" not in {c["name"] for c in inspect(engine).get_columns("ip_cams")}


def test_upgrade_starts_existing_cameras_at_version_1(alembic_cfg):
    """기존 카메라는 버전 1로 시작한다 — 화면이 받은 버전과 비교할 기준이 생긴다."""
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "7927ae6eadfb")
    with engine.begin() as con:
        con.execute(text("INSERT INTO ip_cams (name, rtsp_url, stream_key) VALUES ('a', 'rtsp://x/1', 'ipcam-a')"))

    command.upgrade(cfg, "head")

    with engine.connect() as con:
        assert con.execute(text("SELECT stream_key, version FROM ip_cams")).all() == [("ipcam-a", 1)]


def test_downgrade_removes_version_column(alembic_cfg):
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "head")

    command.downgrade(cfg, "7927ae6eadfb")

    assert "version" not in {c["name"] for c in inspect(engine).get_columns("ip_cams")}


def test_migrations_form_one_line_with_single_head(alembic_cfg):
    """정본(rtsp-streaming)의 migration 을 이 모듈 줄기(f7c2a9d3e1b4) 뒤에 이었다 — 갈래가 둘이면 `alembic upgrade head` 가 멈춘다."""
    cfg, _ = alembic_cfg

    assert ScriptDirectory.from_config(cfg).get_heads() == ["4ac86bf2d931"]


def test_zone_migration_preserves_existing_cameras_on_upgrade_and_downgrade(alembic_cfg):
    cfg, engine = alembic_cfg
    command.upgrade(cfg, "7d6e38756974")
    with engine.begin() as con:
        con.execute(text("INSERT INTO ip_cams (name, rtsp_url, stream_key) VALUES ('a', 'rtsp://x/a', 'cam-a')"))

    command.upgrade(cfg, "4ac86bf2d931")
    with engine.connect() as con:
        assert con.execute(text("SELECT stream_key, zone_points FROM ip_cams")).one() == ("cam-a", None)

    command.downgrade(cfg, "7d6e38756974")
    assert "zone_points" not in {c["name"] for c in inspect(engine).get_columns("ip_cams")}
    with engine.connect() as con:
        assert con.execute(text("SELECT stream_key FROM ip_cams")).scalar_one() == "cam-a"
