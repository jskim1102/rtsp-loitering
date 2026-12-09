"""Process-wide test safety defaults."""

import os
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine


# Ultralytics reads this at import time and otherwise defaults to installing
# missing packages into the active environment.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL") or "sqlite:///:memory:"


@pytest.fixture()
def alembic_cfg(monkeypatch, tmp_path):
    """각 시험의 SQLite 파일에 앱과 같은 Alembic 마이그레이션을 적용한다."""
    url = f"sqlite:///{tmp_path / 'migration.db'}"
    monkeypatch.setattr("app.database.DATABASE_URL", url)
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    engine = create_engine(url)
    yield cfg, engine
    engine.dispose()
