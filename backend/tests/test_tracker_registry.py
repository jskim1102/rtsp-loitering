from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest

from app.tracking.base import Track
from app.tracking.registry import (
    available_trackers,
    create_tracker,
    reserved_trackers,
    tracker_capabilities,
)


def test_track_fields_match_the_public_adapter_contract():
    assert [field.name for field in fields(Track)] == [
        "track_id",
        "bbox",
        "polygon",
        "score",
        "is_new",
    ]


def test_registry_exposes_the_two_ways():
    assert available_trackers() == reserved_trackers() == ["samurai", "detector"]
    assert tracker_capabilities("samurai") == tracker_capabilities("detector") == {"concept_prompt": False}
    assert create_tracker("detector", detector=object()).name == "detector"


def test_registry_builds_samurai_by_default():
    assert create_tracker(backend=SimpleNamespace(device="cpu"), detector=object()).name == "samurai"


def test_unregistered_tracker_name_is_rejected():
    with pytest.raises(ValueError, match="unregistered tracker"):
        create_tracker("sam3")
