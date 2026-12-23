import pytest

from app import config
from app.loitering import LoiteringDetector
from app.tracking.base import Track


def person(track_id, box=(20, 20, 40, 40), mask=None):
    return Track(track_id, box, mask, 0.9, False)


A = person(1)
B = person(2)
OUTSIDE_A = person(1, (70, 20, 90, 40))
LEFT_HALF = [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    return LoiteringDetector(LEFT_HALF, 100, 100)


def test_01_one_person_at_9_9_and_10_seconds(detector):
    assert detector.update(0, [A])["dwell"] == {1: 0}
    assert detector.update(9.9, [A]) == {
        "active": False, "started_at": None, "track_id": None, "dwell": {1: 9.9},
    }
    assert detector.update(10, [A]) == {
        "active": True, "started_at": 10, "track_id": 1, "dwell": {1: 10},
    }


def test_02_last_entrant_sets_the_deadline(detector):
    detector.update(0, [A])
    detector.update(5, [A, B])
    assert not detector.update(10, [A, B])["active"]
    assert detector.update(15, [A, B]) == {
        "active": True, "started_at": 15, "track_id": 2, "dwell": {1: 15, 2: 10},
    }


def test_03_last_entrant_leaves_before_alarm(detector):
    detector.update(0, [A])
    detector.update(5, [A, B])
    assert detector.update(7, [A])["dwell"] == {1: 7, 2: 2}
    assert detector.update(9, [A])["dwell"] == {1: 9}
    assert detector.update(10, [A])["track_id"] == 1


def test_04_person_mask_coverage_and_box_fallback(detector):
    # The left half contains columns 0–49. Both masks use a box wholly inside the zone.
    partial = person(1, mask=[(32, 20), (51, 20), (51, 29), (32, 29)])
    threshold = person(1, mask=[(31, 20), (50, 20), (50, 29), (31, 29)])
    assert detector.update(0, [partial, person(2, (42, 20, 62, 30))])["dwell"] == {}
    assert detector.update(1, [threshold])["dwell"] == {1: 0}  # exactly 19 of 20 columns
    assert detector.update(11, [partial])["active"]  # any remaining overlap preserves a stay

    concave = LoiteringDetector([(0, 0), (1, 0), (1, .4), (.4, .4), (.4, 1), (0, 1)], 101, 101)
    assert concave.update(0, [person(1, (60, 60, 80, 80)), person(2, (10, 60, 30, 80))])["dwell"] == {2: 0}


def test_05_short_loss_continues_and_long_loss_restarts(detector):
    detector.update(0, [A])
    detector.update(3, [])
    assert detector.update(4.5, [A])["dwell"] == {1: 4.5}
    detector.update(5, [])
    assert detector.update(8, [A])["dwell"] == {1: 0}
    assert not detector.update(10, [A])["active"]
    assert detector.update(18, [A])["started_at"] == 18


def test_06_losing_the_last_person_ends_event_after_grace(detector):
    detector.update(0, [A])
    assert detector.update(10, [A])["active"]
    assert detector.update(11, [])["active"]
    assert detector.update(12.9, [])["active"]
    assert detector.update(13, []) == {
        "active": False, "started_at": None, "track_id": None, "dwell": {},
    }


def test_06_someone_seen_outside_the_zone_has_left(detector):
    # user recording 2026-12-23: the alarm came on seconds after the person had walked out
    empty = {"active": False, "started_at": None, "track_id": None, "dwell": {}}
    detector.update(0, [A])
    assert detector.update(9, [OUTSIDE_A]) == empty
    assert detector.update(10, [OUTSIDE_A]) == empty
    assert detector.update(11, [A])["dwell"] == {1: 0}  # coming back starts over
    assert detector.update(20.5, [person(1, (45, 20, 65, 40))])["dwell"] == {1: 9.5}  # partly inside has not left
    assert detector.update(21, [A])["active"]
    assert detector.update(21.1, [OUTSIDE_A]) == empty


def test_07_new_arrivals_preserve_active_event(detector):
    detector.update(0, [A])
    detector.update(10, [A])
    detector.update(12, [A, B])
    detector.update(13, [B])
    assert detector.update(15, [B]) == {
        "active": True, "started_at": 10, "track_id": 1, "dwell": {2: 3},
    }
    detector.update(16, [])
    assert not detector.update(19, [A])["active"]  # no previous occupant remains


def test_08_first_eligible_capture_never_announces_early(detector):
    entry = 1_700_000_000.25
    for delta in (0, 6, 9.999):
        assert not detector.update(entry + delta, [A])["active"]
    first_eligible = entry + 11.25
    status = detector.update(first_eligible, [A])
    assert status["active"]
    assert status["started_at"] == entry + 10 <= first_eligible
    assert not detector.update(entry + 1, [A])["active"]  # capture clock moved backwards


def test_09_small_backward_capture_step_keeps_stays_and_event(detector):
    detector.update(0, [A])
    assert detector.update(5, [A])["dwell"] == {1: 5}
    assert detector.update(4.8, [A])["dwell"] == {1: 5}  # capture.py re-anchored its clock
    assert detector.update(10, [A])["active"]
    status = detector.update(9.75, [A])
    assert status == {"active": True, "started_at": 10, "track_id": 1, "dwell": {1: 10}}
    assert detector.update(11, [A])["dwell"] == {1: 11}
