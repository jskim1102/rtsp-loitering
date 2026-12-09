"""SAMURAI tracker registry."""

from __future__ import annotations

from typing import Any

from app import config
from app.tracking.base import TrackerAdapter
from app.tracking.samurai_adapter import SamuraiAdapter


def reserved_trackers() -> list[str]:
    return available_trackers()


def available_trackers() -> list[str]:
    return [SamuraiAdapter.name]


def tracker_capabilities(name: str) -> dict[str, bool]:
    if name != SamuraiAdapter.name:
        raise ValueError(f"tracker is not available: {name}")
    return dict(SamuraiAdapter.capabilities)


def create_tracker(name: str | None = None, **kwargs: Any) -> TrackerAdapter:
    selected = name or config.TRACKER_DEFAULT
    if selected != SamuraiAdapter.name:
        raise ValueError(f"unregistered tracker: {selected}")
    return SamuraiAdapter(**kwargs)
