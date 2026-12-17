"""Tracker registry: samurai (YOLO finds, SAM2 follows) and detector (YOLO alone, IDs kept by position)."""

from __future__ import annotations

from typing import Any

from app import config
from app.tracking.base import TrackerAdapter
from app.tracking.detector_adapter import DetectorAdapter
from app.tracking.samurai_adapter import SamuraiAdapter

_ADAPTERS = {adapter.name: adapter for adapter in (SamuraiAdapter, DetectorAdapter)}


def reserved_trackers() -> list[str]:
    return available_trackers()


def available_trackers() -> list[str]:
    return list(_ADAPTERS)


def tracker_capabilities(name: str) -> dict[str, bool]:
    if name not in _ADAPTERS:
        raise ValueError(f"tracker is not available: {name}")
    return dict(_ADAPTERS[name].capabilities)


def create_tracker(name: str | None = None, **kwargs: Any) -> TrackerAdapter:
    selected = name or config.TRACKER_DEFAULT
    if selected not in _ADAPTERS:
        raise ValueError(f"unregistered tracker: {selected}")
    return _ADAPTERS[selected](**kwargs)
