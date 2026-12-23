"""The detector way never shows one person under two IDs, and an unseen ID does not linger."""

import pytest

from app.tracking.detector import Detection
from app.tracking.registry import create_tracker


class Detector:
    detections = []

    def detect(self, frame):
        return self.detections


def _session(**config):
    detector = Detector()
    adapter = create_tracker("detector", detector=detector)
    return detector, adapter.create_session("camera", {"confirm_frames": 1, **config})


def _box(left, top, right, bottom, score=0.9):
    return Detection((left, top, right, bottom), score, None)


def _ids(tracks):
    return sorted(track.track_id for track in tracks)


FULL = _box(0, 0, 40, 100)  # one person, 40 wide and 100 tall
UPPER = _box(4, 2, 36, 60)  # the same person's upper body, wholly inside FULL


# --- same-frame duplicates (failed before the fix) ---


def test_a_second_box_inside_a_known_person_gets_no_second_id():
    detector, session = _session()
    detector.detections = [FULL]
    assert _ids(session.update(None, 0.0)) == [0]
    detector.detections = [UPPER, FULL]  # YOLO also boxes the upper body, listed first
    assert [(track.track_id, track.bbox) for track in session.update(None, 0.1)] == [(0, FULL.bbox)]


def test_a_repeated_inner_box_never_becomes_a_confirmed_person():
    detector, session = _session(confirm_frames=3)
    shown = set()
    for frame in range(10):
        detector.detections = [FULL, UPPER]
        shown |= {track.track_id for track in session.update(None, frame / 10)}
    assert shown == {0}


def test_a_person_first_seen_in_part_keeps_the_id_when_the_whole_body_shows():
    detector, session = _session()
    detector.detections = [UPPER]  # behind a partition: upper body only
    assert _ids(session.update(None, 0.0)) == [0]
    detector.detections = [FULL, UPPER]  # steps out; YOLO still boxes the upper body too
    assert _ids(session.update(None, 0.1)) == [0]


def test_two_ids_on_one_person_show_only_the_older_and_the_younger_is_forgotten():
    detector, session = _session(keep_seconds=1.0)
    detector.detections = [FULL]
    session.update(None, 0.0)
    detector.detections = [FULL, _box(30, 0, 70, 100)]  # sticks out (overlap 0.25 of a box): a second ID
    assert _ids(session.update(None, 0.1)) == [0, 1]
    for step in range(2, 20):  # the second box now sits inside the first: the same person
        detector.detections = [FULL, _box(10, 0, 40, 100)]
        assert _ids(session.update(None, step / 10)) == [0]
    detector.detections = [FULL, _box(30, 0, 70, 100)]  # ID 1 was forgotten, not revived
    assert _ids(session.update(None, 2.0)) == [0, 2]


A = _box(100, 100, 160, 300)  # person A
B = _box(180, 100, 240, 300)  # person B next to A (gap 0.4 body height)
B_UPPER = _box(185, 105, 235, 220)  # B's upper body, inside B and within reach of A's last box


def test_an_inner_box_after_a_leaver_never_gives_the_leavers_id_to_the_one_who_stayed():
    detector, session = _session(keep_seconds=2.0)
    detector.detections = [A]
    assert _ids(session.update(None, 0.0)) == [0]
    detector.detections = [A, B]
    assert _ids(session.update(None, 0.1)) == [0, 1]
    detector.detections = [B]  # A leaves; ID 0 is still remembered
    assert _ids(session.update(None, 0.2)) == [1]
    detector.detections = [B, B_UPPER]  # one upper-body duplicate on B
    assert [(track.track_id, track.bbox) for track in session.update(None, 0.3)] == [(1, B.bbox)]
    detector.detections = [B]
    assert _ids(session.update(None, 0.4)) == [1]


def test_the_one_who_stayed_alarms_after_its_own_loiter_time_not_the_leavers(monkeypatch):
    # verify-loitering/detector/l4_repro.py: the first alarm came 5 s after B arrived instead of 10 s.
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0, 0), (1, 0), (1, 1), (0, 1)], 640, 480)
    first_alarm = None
    for step in range(251):
        ts = round(step * 0.1, 2)
        detector.detections = [A] if ts < 8.0 else [A, B] if ts < 10.0 else [B]  # B arrives at 8 s, A leaves at 10 s
        if ts == 11.0:
            detector.detections = [B, B_UPPER]
        status = zone.update(ts, session.update(None, ts))
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] >= 18.0 and first_alarm[1] == 1


def test_a_loiterer_hidden_inside_a_passer_by_keeps_its_id_and_dwell(monkeypatch):
    # A far loiterer's small box sits wholly inside a near passer-by's box for about 1 s: its ID must not be dropped.
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0, 0), (1, 0), (1, 1), (0, 1)], 640, 480)
    first_alarm = None
    for step in range(301):
        ts = round(step * 0.1, 2)
        detector.detections = [_box(300, 150, 330, 230)]  # loiterer C stands still
        if 5.0 <= ts < 8.0:
            x = int(200 + (ts - 5.0) * 60)  # passer-by B walks left to right in front of C
            detector.detections = detector.detections + [_box(x, 120, x + 70, 330)]
        status = zone.update(ts, session.update(None, ts))
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] <= 10.5 and first_alarm[1] == 0


def test_a_dropped_younger_id_never_takes_the_person_back_when_the_whole_body_box_is_missed():
    detector, session = _session(keep_seconds=2.0)
    detector.detections = [FULL]
    session.update(None, 0.0)
    detector.detections = [FULL, _box(14, 0, 48, 100)]  # a duplicate sticking out (overlap 0.76 of a box): a second ID
    assert _ids(session.update(None, 0.1)) == [0, 1]
    inner = _box(12, 0, 40, 100)  # the duplicate moves inside FULL; it is nearer to ID 1's last box than to ID 0's
    for step in range(2, 100):  # 10 s, five times keep_seconds; YOLO misses the whole-body box every 10th frame
        detector.detections = [inner] if step % 10 == 0 else [FULL, inner]
        assert _ids(session.update(None, step / 10)) == [0], f"frame {step}"


@pytest.mark.parametrize("inner", [UPPER, _box(4, 2, 23, 60)])  # overlap 0.69 and 0.47 of the duplicate's last box
def test_a_second_id_is_dropped_though_the_inner_box_shifted_from_its_last_box(inner):
    detector, session = _session(keep_seconds=2.0)
    detector.detections = [FULL]
    session.update(None, 0.0)
    detector.detections = [FULL, _box(14, 0, 48, 80)]  # a duplicate sticking out: a second ID
    assert _ids(session.update(None, 0.1)) == [0, 1]
    detector.detections = [FULL, inner]  # now a box inside the whole body: the second ID's last box touches that body
    assert _ids(session.update(None, 0.2)) == [0]
    for step in range(3, 30):  # the whole-body box is missed from here on; the person keeps the older ID
        detector.detections = [UPPER]
        assert _ids(session.update(None, step / 10)) == [0], f"frame {step}"


def test_a_neighbour_missed_for_one_frame_keeps_its_id_while_a_person_is_boxed_twice(monkeypatch):
    # verify2 n3.py: A's dropped inner box linked to B's ID and deleted it, so B alarmed 8 s late under a new ID.
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0.5, 0), (1, 0), (1, 1), (0.5, 1)], 500, 400)  # B's half only
    a, b = _box(100, 100, 160, 300), _box(295, 100, 355, 300)
    first_alarm = None
    for step in range(151):
        ts = round(step * 0.1, 2)
        detector.detections = [a, b]
        if ts == 8.0:  # A boxed twice; YOLO misses B this one frame. B is in reach of the inner box, not of the outer
            detector.detections = [_box(85, 100, 161, 300), _box(105, 120, 155, 280, 0.8)]
        tracks = session.update(None, ts)
        if ts == 8.1:
            assert _ids(tracks) == [0, 1]
        status = zone.update(ts, tracks)
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] <= 10.5 and first_alarm[1] == 1


# --- already correct; pinned: letting an outer box take an ID through the boxes inside it broke each of these ---


def test_a_passer_by_covering_two_far_loiterers_drops_neither_id(monkeypatch):
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0.45, 0.29), (0.6, 0.29), (0.6, 0.5), (0.45, 0.5)], 640, 480)  # around C1 and C2
    first_alarm = None
    for step in range(151):
        ts = round(step * 0.1, 2)
        detector.detections = [_box(300, 150, 330, 230), _box(335, 150, 365, 230)]  # loiterers C1 and C2 stand still
        if ts >= 5.0:
            x = int(100 + (ts - 5.0) * 60)  # a near passer-by covers both for about 1 s
            detector.detections = detector.detections + [_box(x, 100, x + 120, 330)]
        tracks = session.update(None, ts)
        if ts == 10.0:  # the passer-by has passed
            assert _ids(tracks) == [0, 1, 2]
        status = zone.update(ts, tracks)
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] <= 10.5 and first_alarm[1] == 0


def test_a_passer_by_who_fully_hides_a_loiterer_keeps_its_own_id(monkeypatch):
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0.45, 0.29), (0.53, 0.29), (0.53, 0.5), (0.45, 0.5)], 640, 480)  # around C
    first_alarm = None
    for step in range(301):
        ts = round(step * 0.1, 2)
        detector.detections = [_box(300, 150, 330, 230)]  # loiterer C stands still
        if 5.0 <= ts < 8.0:
            x = int(200 + (ts - 5.0) * 60)  # passer-by P walks in front of C; YOLO misses C while P fully hides it
            detector.detections = [_box(x, 120, x + 70, 330)] + ([] if 290 <= x <= 300 else detector.detections)
        tracks = session.update(None, ts)
        if ts == 6.8:  # C is seen again
            assert sorted((track.track_id, track.bbox[0]) for track in tracks) == [(0, 300), (1, 308)]
        status = zone.update(ts, tracks)
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] <= 10.5 and first_alarm[1] == 0


@pytest.mark.parametrize("speed", [60, 160, 300])  # px/s; from 160 the passer-by's own last box overlaps it under 0.8
def test_a_passer_by_at_any_walking_speed_never_takes_the_loiterers_id(monkeypatch, speed):
    from app import config
    from app.loitering import LoiteringDetector

    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    detector, session = _session(keep_seconds=2.0, confirm_frames=3)
    zone = LoiteringDetector([(0.45, 0.29), (0.53, 0.29), (0.53, 0.5), (0.45, 0.5)], 640, 480)  # around C
    first_alarm = None
    for step in range(151):
        ts = round(step * 0.1, 2)
        detector.detections = [_box(300, 150, 330, 230)]  # loiterer C stands still
        x = int(150 + (ts - 5.0) * speed)  # passer-by P, 70 px wide, walks in front of C
        if ts >= 5.0 and x < 640:
            detector.detections = detector.detections + [_box(x, 120, x + 70, 330)]
        tracks = session.update(None, ts)
        assert all(track.bbox[0] == 300 for track in tracks if track.track_id == 0), ts
        status = zone.update(ts, tracks)
        if status["active"] and first_alarm is None:
            first_alarm = (ts, status["track_id"])
    assert first_alarm is not None and first_alarm[0] <= 10.5 and first_alarm[1] == 0


# --- already correct; pinned so it stays so ---


def test_one_box_between_two_ids_continues_only_one_and_the_other_ages_out():
    # detector_adapter.py: a track is linked only if neither it nor the detection is linked yet.
    detector, session = _session(keep_seconds=1.0)
    detector.detections = [_box(0, 0, 40, 100), _box(50, 0, 90, 100)]
    assert _ids(session.update(None, 0.0)) == [0, 1]
    for step in range(1, 11):  # one box between them, nearer to 0, for 1.0 s
        detector.detections = [_box(24, 0, 64, 100)]
        assert _ids(session.update(None, step / 10)) == [0]
    detector.detections = [_box(24, 0, 64, 100), _box(50, 0, 90, 100)]  # a neighbour never kept ID 1 alive
    assert _ids(session.update(None, 1.1)) == [0, 2]


def test_people_overlapping_below_the_duplicate_share_keep_both_ids():
    detector, session = _session()
    detector.detections = [_box(0, 0, 40, 100), _box(10, 0, 50, 100)]  # overlap 0.75 of a box: two people
    assert _ids(session.update(None, 0.0)) == [0, 1]
    assert _ids(session.update(None, 0.1)) == [0, 1]


def test_an_unseen_id_is_forgotten_after_the_keep_time_even_while_others_are_seen():
    detector, session = _session(keep_seconds=1.0)
    detector.detections = [_box(0, 0, 40, 100), _box(300, 0, 340, 100)]
    session.update(None, 0.0)
    detector.detections = [_box(300, 0, 340, 100)]  # person 0 hides; person 1 stays far away
    for step in range(1, 11):
        assert _ids(session.update(None, step / 10)) == [1]
    detector.detections = [_box(0, 0, 40, 100), _box(300, 0, 340, 100)]
    assert _ids(session.update(None, 1.1)) == [1, 2]


# --- a passer-by in front of a seated person (user recording 2026-12-23: the two swapped IDs) ---

SEATED = (730, 340, 833, 545)
WALKER = [  # real boxes at 13 frames/s; the seated person is missed on frames 5 to 20, while the walker covers them
    (593, 330, 702, 661), (610, 328, 708, 646), (615, 327, 718, 645), (622, 329, 720, 621), (624, 328, 731, 622),
    (626, 328, 741, 623), (633, 328, 748, 624), (642, 327, 761, 616), (666, 323, 800, 614), (695, 320, 812, 570),
    (706, 315, 832, 564), (704, 313, 830, 563), (701, 314, 839, 564), (704, 315, 860, 568), (714, 314, 873, 574),
    (722, 312, 880, 578), (740, 307, 882, 580), (756, 307, 881, 584), (768, 304, 881, 584), (792, 304, 885, 584),
    (798, 303, 888, 583), (801, 303, 900, 584), (806, 306, 917, 584), (806, 306, 924, 586), (812, 306, 932, 586),
    (828, 306, 950, 579), (840, 304, 958, 580), (865, 304, 976, 576), (884, 305, 977, 563),
]


@pytest.mark.parametrize("walker_first", [True, False])  # which of the two has the older ID
def test_a_passer_by_and_the_seated_person_they_cover_both_keep_their_ids(walker_first):
    detector, session = _session(keep_seconds=5.0)
    walker_id, seated_id = (0, 1) if walker_first else (1, 0)
    for step, box in enumerate(WALKER):
        people = [_box(*box)] + ([] if 5 <= step <= 20 else [_box(*SEATED)])
        detector.detections = people if walker_first else people[::-1]
        ids = {track.bbox: track.track_id for track in session.update(None, step / 13)}
        assert ids.pop(box) == walker_id, f"frame {step}"
        assert set(ids.values()) <= {seated_id}, f"frame {step}"
    assert ids == {SEATED: seated_id}


@pytest.mark.parametrize("missed", [("seated", "stander"), ("stander", "seated")])
def test_someone_standing_in_front_does_not_swap_when_each_is_missed_in_turn(missed):
    # Putting whoever was seen on the previous frame first, whatever the fit, swapped these two for good.
    detector, session = _session(keep_seconds=5.0)
    boxes = {"seated": (585, 340, 695, 560), "stander": (505, 240, 655, 640)}
    for step in range(20):
        gone = {8: missed[0], 9: missed[1]}.get(step)
        detector.detections = [_box(*box) for name, box in boxes.items() if name != gone]
        ids = {track.bbox: track.track_id for track in session.update(None, step / 13)}
        assert ids == {box: i for i, (name, box) in enumerate(boxes.items()) if name != gone}, f"frame {step}"
