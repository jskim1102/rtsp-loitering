"""One person, one SAMURAI ID: claims, misses, same-frame births, re-anchoring, duplicates, and the loitering judge."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

from app import config
from app.loitering import LoiteringDetector
from app.tracking.confirm import RawTrack
from app.tracking.detector import Detection
from app.tracking.sam2_backend import Sam2Backend
from app.tracking.samurai_adapter import SamuraiAdapter

# Boxes are (left, top, right, bottom) with exclusive right and bottom edges, like Sam2Backend's.
PERSON = (0, 0, 20, 40)
BACKGROUND = (200, 0, 220, 40)


def rect(box):
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)]


def shifted(box, dx):
    return (box[0] + dx, box[1], box[2] + dx, box[3])


class Backend:
    """SAM2 stand-in: each object shows the box the test placed, None = SAM2 says not visible."""

    device = "cpu"

    def __init__(self):
        self.added, self.reanchored, self.removed = [], [], []
        self.shapes = {}

    def create_session(self, camera_id):
        return {"next": 0, "objects": []}

    def place(self, track_id, box, polygon=None):
        self.shapes[track_id] = (box, polygon)

    def add_object(self, handle, bbox):
        track_id = handle["next"]
        handle["next"] += 1
        handle["objects"].append(track_id)
        self.added.append((track_id, bbox))
        self.place(track_id, bbox)
        return track_id

    def reanchor_object(self, handle, track_id, bbox):
        self.reanchored.append((track_id, bbox))
        self.place(track_id, bbox)

    def propagate(self, handle, frame):
        tracks = []
        for track_id in handle["objects"]:
            box, polygon = self.shapes[track_id]
            if box is not None:
                tracks.append(RawTrack(track_id, box, polygon, 0.9))
        return tracks

    def remove_object(self, handle, track_id):
        if track_id in handle["objects"]:
            handle["objects"].remove(track_id)
        self.removed.append(track_id)

    def close(self, handle):
        handle.clear()


class Detector:
    detections = ()

    def detect(self, frame):
        return list(self.detections)


def start(**config):
    backend, detector = Backend(), Detector()
    session = SamuraiAdapter(backend=backend, detector=detector).create_session(
        "camera", {"confirm_frames": 1, **config}
    )
    return backend, detector, session


def person(box=PERSON, score=0.9, polygon=None):
    return Detection(box, score, polygon)


def ids(tracks):
    return sorted(t.track_id for t in tracks)


def born(backend):
    return [track_id for track_id, _ in backend.added]


def test_drift_off_the_person_is_reanchored_instead_of_a_new_id():
    backend, detector, session = start()
    detector.detections = [person()]
    for dx in (0, 0, 0, 12, 30, 30, 30):  # box IoU at dx 12 is 0.25, at dx 30 it is 0
        # After a re-anchor the fresh SAM2 session follows the person again.
        if backend.added and not backend.reanchored:
            backend.place(0, shifted(PERSON, dx))
        session.update(None, 0)
    assert backend.added == [(0, PERSON)]
    assert backend.reanchored == [(0, PERSON)]
    assert ids(session.update(None, 0)) == [0]


def test_a_neighbour_does_not_take_the_id_of_a_person_yolo_missed_once():
    backend, detector, session = start()
    b, a = (10, 0, 30, 40), (0, 0, 20, 40)  # A stands half in front of B: box IoU 1/3
    detector.detections = [person(b)]
    session.update(None, 0)
    session.update(None, 0)
    detector.detections = [person(a)]  # YOLO misses the half-hidden B while A steps in
    session.update(None, 0)
    assert backend.reanchored == [] and born(backend) == [0]
    assert backend.shapes[0][0] == b and session.unmatched_tracks == {0}


def test_old_track_returning_to_its_person_is_dropped_at_once():
    backend, detector, session = start()
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, BACKGROUND)  # SAM2 jumps to the background: the person gets ID 1
    session.update(None, 0)
    assert born(backend) == [0, 1]
    backend.place(0, PERSON)  # SAM2 memory brings track 0 back onto the same person
    session.update(None, 0)
    assert backend.removed == [1] and session.handle["objects"] == [0]
    for _ in range(40):
        tracks = session.update(None, 0)
    assert ids(tracks) == [0] and backend.removed == [1]


def test_frames_where_sam2_hides_the_mask_still_count_as_misses():
    backend, detector, session = start(person_miss_frames=5)
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    detector.detections = []  # the person left; the mask stays on the background but blinks out
    for frame in range(12):
        backend.place(0, None if frame % 3 == 2 else BACKGROUND)
        session.update(None, 0)
    assert backend.removed == [0]
    assert session.handle["objects"] == []


def test_two_detections_of_one_person_in_one_frame_make_one_id():
    backend, detector, session = start()
    detector.detections = [person(), person((0, 0, 20, 20), 0.8)]  # whole body and upper body
    session.update(None, 0)
    assert born(backend) == [0]


def test_a_part_box_born_beside_its_person_in_one_frame_is_dropped_in_that_frame():
    backend, detector, session = start()
    detector.detections = [person(), person((5, 0, 15, 10), 0.8)]  # whole body and head: box IoU 0.125
    session.update(None, 0)
    assert session.handle["objects"] == [0] and backend.removed == [1]
    detector.detections = [person()]
    for _ in range(3):
        assert ids(session.update(None, 0)) == [0]


def test_of_two_tracks_on_one_person_the_detected_one_is_kept_even_if_newer():
    backend, detector, session = start()
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, (6, 0, 14, 8))  # track 0 shrinks to the head: box IoU 0.08, so the person gets ID 1
    session.update(None, 0)
    assert born(backend) == [0, 1]
    assert backend.removed == [0]
    assert ids(session.update(None, 0)) == [1]


@pytest.mark.parametrize("claimed", ["neither", "both"])
def test_of_two_tracks_on_one_person_the_older_is_kept_when_detections_do_not_decide(claimed):
    backend, detector, session = start()
    upper = (0, 0, 20, 20)
    detector.detections = [person(), person(BACKGROUND)]
    session.update(None, 0)
    backend.place(1, upper)  # track 1 collapsed onto the upper body of track 0's person
    detector.detections = [] if claimed == "neither" else [person(), person(upper)]
    tracks = session.update(None, 0)
    assert backend.removed == [1]
    assert ids(tracks) == [0]


def test_a_person_standing_in_front_of_another_keeps_both_ids():
    # The adult's box holds the child's box, but the adult's SAM2 mask goes around the child.
    adult, child = (0, 0, 40, 80), (10, 41, 30, 80)
    around = [(0, 0), (39, 0), (39, 79), (30, 79), (30, 40), (10, 40), (10, 79), (0, 79)]
    backend, detector, session = start()
    detector.detections = [person(adult, polygon=around), person(child, polygon=rect(child))]
    session.update(None, 0)
    assert born(backend) == [0, 1] and backend.removed == []
    backend.place(0, adult, around)
    backend.place(1, child, rect(child))
    for _ in range(3):
        assert ids(session.update(None, 0)) == [0, 1]
    assert backend.removed == []


# A box-only YOLO (polygon None): a new or re-anchored track is the detection rectangle until SAM2 masks it.
ADULT, CHILD = (0, 0, 40, 80), (10, 41, 30, 80)
AROUND_CHILD = [(0, 0), (39, 0), (39, 79), (30, 79), (30, 40), (10, 40), (10, 79), (0, 79)]


def show_masks(backend, session):
    # What SAM2 shows: the child keeps its own mask, the adult's mask goes around the child.
    for track_id in session.handle["objects"]:
        box = backend.shapes[track_id][0]
        backend.place(track_id, box, AROUND_CHILD if box == ADULT else rect(box))


def test_an_adult_appearing_behind_a_tracked_child_gets_one_lasting_id():
    backend, detector, session = start()
    detector.detections = [person(CHILD)]
    session.update(None, 0)
    detector.detections = [person(CHILD), person(ADULT)]  # the adult's box holds the child's whole mask
    for _ in range(6):
        show_masks(backend, session)
        tracks = session.update(None, 0)
    assert born(backend) == [0, 1] and backend.removed == []
    assert ids(tracks) == [0, 1]


@pytest.mark.parametrize("order", ["back-first", "front-first"])
def test_an_adult_and_a_child_appearing_together_are_both_tracked_from_the_next_frame(order):
    backend, detector, session = start()
    detector.detections = [person(ADULT), person(CHILD)]
    if order == "front-first":
        detector.detections.reverse()
    for _ in range(5):
        show_masks(backend, session)
        tracks = session.update(None, 0)
    # Two rectangles in one frame cannot tell a child from a part box, so the second waits for SAM2's mask.
    assert born(backend) == [0, 1, 2] and backend.removed == [1]
    assert ids(tracks) == [0, 2]


def test_a_reanchored_adult_box_does_not_remove_the_child_in_front():
    backend, detector, session = start()
    detector.detections = [person(ADULT), person(CHILD)]
    for _ in range(3):
        show_masks(backend, session)
        session.update(None, 0)
    assert session.handle["objects"] == [0, 2]
    backend.place(0, shifted(ADULT, 25))  # the adult's mask slides right: box IoU 0.23
    session.update(None, 0)
    assert backend.reanchored == [(0, ADULT)] and backend.removed == [1]
    show_masks(backend, session)
    assert ids(session.update(None, 0)) == [0, 2] and born(backend) == [0, 1, 2]


# Loitering judge: a 100 x 100 frame whose zone is the left half (columns 0-49).
ZONE = [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]
INSIDE, OUTSIDE = (10, 20, 30, 60), (60, 20, 80, 60)


@pytest.fixture
def judge(monkeypatch):
    monkeypatch.setattr(config, "LOITER_SECONDS", 10.0)
    monkeypatch.setattr(config, "LOITER_INSIDE_RATIO", 0.95)
    monkeypatch.setattr(config, "LOITER_EXIT_GRACE_SEC", 2.0)
    return LoiteringDetector(ZONE, 100, 100)


def test_a_mask_drifting_into_the_zone_is_reanchored_and_raises_no_alarm(judge):
    # Two updates a second: the old 30-miss budget would have kept the drifted mask in the zone for 15 s.
    backend, detector, session = start()
    detector.detections = [person(OUTSIDE)]
    drift = [OUTSIDE] * 4 + [(50, 20, 70, 60)] + [INSIDE] * 55  # box IoU 1/3, then 0
    for frame, box in enumerate(drift):
        if backend.added and not backend.reanchored:
            backend.place(0, box)
        status = judge.update(frame * 0.5, session.update(None, frame * 0.5))
        assert not status["active"], frame * 0.5
    assert born(backend) == [0] and backend.reanchored == [(0, OUTSIDE)]


def test_a_ghost_left_in_the_zone_is_dropped_and_raises_no_alarm(judge):
    backend, detector, session = start()
    detector.detections = [person(OUTSIDE)]
    for frame in range(200):  # ten updates a second
        if frame == 4:
            detector.detections = []  # the person walked out of the picture
        if frame >= 4:
            # The mask slid onto the background inside the zone; SAM2 hides it every third update.
            backend.place(0, None if frame % 3 == 2 else INSIDE)
        status = judge.update(frame / 10, session.update(None, frame / 10))
        assert not status["active"], frame / 10
    assert backend.removed == [0]


def test_a_reanchored_person_keeps_the_dwell_time_and_the_id(judge):
    backend, detector, session = start()
    detector.detections = [person(INSIDE)]
    drift = [INSIDE] * 4 + [(20, 20, 40, 60)] + [OUTSIDE] * 17  # box IoU 1/3, then 0
    for frame, box in enumerate(drift):
        if backend.added and not backend.reanchored:
            backend.place(0, box)
        status = judge.update(frame * 0.5, session.update(None, frame * 0.5))
    assert born(backend) == [0] and backend.reanchored == [(0, INSIDE)]
    # The track is first shown on the update after its birth (0.5 s) and its stay runs on through the re-anchor.
    assert status == {"active": True, "started_at": 10.5, "track_id": 0, "dwell": {0: 10.0}}


@pytest.mark.parametrize("rate", [2, 3])
def test_a_ghost_is_dropped_by_time_before_the_threshold_at_low_update_rates(judge, rate):
    # At 2-3 updates a second the 30-miss budget alone kept the ghost in the zone for 10-15 s.
    backend, detector, session = start()
    detector.detections = [person(OUTSIDE)]
    for frame in range(30 * rate):
        if frame == 4:
            detector.detections = []  # the person walked out of the picture
        if frame >= 4:
            backend.place(0, INSIDE)  # the mask slid onto the background inside the zone
        status = judge.update(frame / rate, session.update(None, frame / rate))
        assert not status["active"], frame / rate
    assert backend.removed == [0]


def test_a_second_box_of_a_held_person_does_not_reanchor_a_ghost_beside_it():
    backend, detector, session = start()
    ghost, wide = (20, 0, 40, 40), (0, 0, 25, 40)  # box IoU with PERSON: 0 and 0.8; wide with ghost: 0.125
    detector.detections = [person()]
    session.update(None, 0.0)
    session.update(None, 0.1)
    backend.place(0, ghost)  # the mask jumped onto the background beside the person: the person gets ID 1
    session.update(None, 0.2)
    assert born(backend) == [0, 1]
    detector.detections = [person(), person(wide, 0.8)]
    tracks = session.update(None, 0.3)
    assert backend.reanchored == [] and backend.removed == []
    assert ids(tracks) == [0, 1] and backend.shapes[0][0] == ghost


def test_a_mask_sam2_hides_for_one_update_keeps_its_id_and_alarm(judge):
    # One update a second: a second ID for the same person would remove the first and drop the alarm for 11 s.
    backend, detector, session = start()
    detector.detections = [person(INSIDE)]
    alarmed = False
    for t in range(40):
        if backend.added:
            backend.place(0, None if t == 15 else (11, 21, 30, 60))  # a little off YOLO's box: IoU 0.95
        tracks = session.update(None, float(t))
        status = judge.update(float(t), tracks)
        if t == 15:
            assert [(x.track_id, x.bbox) for x in tracks] == [(0, INSIDE)]
        assert status["active"] or not alarmed, t
        alarmed = status["active"]
    assert alarmed and born(backend) == [0] and backend.removed == []


@pytest.mark.parametrize("rate, gap", [(10, 10), (1, 1)])  # missed too often, missed too long ago
def test_a_ghost_does_not_hand_its_id_to_the_next_person(judge, rate, gap):
    ghost = (22, 20, 42, 60)  # A's mask slid right, still in the zone: box IoU 0.25 with INSIDE
    backend, detector, session = start()
    for frame in range(6 * rate + gap + 9 * rate):
        t = frame / rate
        if frame < 6 * rate:  # A stands in the zone for 6 s
            detector.detections = [person(INSIDE)]
            backend.place(0, INSIDE)
        elif frame < 6 * rate + gap:  # A left; the mask stays on the background
            detector.detections = []
            backend.place(0, ghost)
        else:  # B stands where A stood for 9 s; SAM2 keeps the ghost until told otherwise
            detector.detections = [person(INSIDE)]
            for track_id in session.handle["objects"]:
                backend.place(track_id, INSIDE if track_id or backend.reanchored else ghost)
        status = judge.update(t, session.update(None, t))
        assert not status["active"], t
    assert backend.reanchored == [] and born(backend) == [0, 1]


@pytest.mark.parametrize("rate", [1, 2, 3])
def test_the_reanchor_frame_shows_the_detection_not_the_drifted_mask(judge, rate):
    edge, drift = (40, 20, 60, 60), (30, 20, 50, 60)  # half in the zone, and wholly in it: box IoU 1/3
    backend, detector, session = start()
    detector.detections = [person(edge)]
    for frame, box in enumerate([edge] * 4 + [drift] + [edge] * 20):
        if backend.added and not backend.reanchored:
            backend.place(0, box)
        tracks = session.update(None, frame / rate)
        if frame == 4:
            assert backend.reanchored == [(0, edge)] and [x.bbox for x in tracks] == [edge]
        status = judge.update(frame / rate, tracks)
        assert not status["active"], frame / rate


@pytest.mark.parametrize("interval", [2.2, 3.0])  # autotune may space updates past 1 s under load
def test_at_slow_updates_one_missed_detection_keeps_the_id_and_alarm(judge, interval):
    backend, detector, session = start()
    alarmed = False
    for frame in range(int(40 / interval)):
        detector.detections = [] if frame % 4 == 3 else [person(INSIDE)]  # YOLO misses every fourth update
        for track_id in session.handle["objects"]:
            backend.place(track_id, INSIDE)
        alarmed = judge.update(frame * interval, session.update(None, frame * interval))["active"] or alarmed
    assert alarmed and born(backend) == [0] and backend.removed == []


@pytest.mark.parametrize("interval", [2.2, 3.0])
def test_at_slow_updates_a_drift_right_after_a_detection_is_reanchored(judge, interval):
    backend, detector, session = start()
    detector.detections = [person(INSIDE)]
    for frame in range(8):
        if backend.added and not backend.reanchored:
            backend.place(0, INSIDE if frame < 5 else (20, 20, 40, 60))  # box IoU 1/3
        session.update(None, frame * interval)
    assert backend.reanchored == [(0, INSIDE)] and born(backend) == [0] and backend.removed == []


@pytest.mark.parametrize("late", [0.0, 0.05])
def test_two_misses_at_one_update_a_second_keep_a_standing_persons_id_and_alarm(judge, late):
    backend, detector, session = start()
    for frame in range(20):
        t = frame + (late if frame == 4 else 0.0)  # the second missed update arrives a little late
        detector.detections = [] if frame in (3, 4) else [person(INSIDE)]
        for track_id in session.handle["objects"]:
            backend.place(track_id, INSIDE)  # SAM2 keeps the mask on the person
        status = judge.update(t, session.update(None, t))
    assert born(backend) == [0] and backend.removed == []
    assert status["active"] and status["track_id"] == 0 and status["started_at"] == 11.0


@pytest.mark.parametrize("period", [8, 10, 12])
def test_two_misses_every_few_updates_at_one_a_second_still_alarm(judge, period):
    backend, detector, session = start()
    for frame in range(20):
        t = frame * 1.02
        detector.detections = [] if frame % period >= period - 2 else [person(INSIDE)]
        for track_id in session.handle["objects"]:
            backend.place(track_id, INSIDE)
        status = judge.update(t, session.update(None, t))
    assert born(backend) == [0] and backend.removed == []
    assert status["active"] and status["started_at"] == pytest.approx(1.02 + 10)


@pytest.mark.parametrize("interval", [1.0, 1.5, 2.2, 3.0, 3.9])
def test_a_ghost_goes_before_the_threshold_less_the_exit_grace_however_slow_the_updates(interval):
    backend, detector, session = start()
    detector.detections = [person(INSIDE)]
    session.update(None, 0.0)
    detector.detections = []  # the person left; the mask stays where they stood
    frame = 0
    while not backend.removed:
        frame += 1
        session.update(None, frame * interval)
    assert frame * interval < 10.0 - 2.0  # LOITER_SECONDS less LOITER_EXIT_GRACE_SEC
    assert frame >= (3 if interval <= 1.0 else 2)


@pytest.mark.parametrize("rate", [2, 3])
def test_a_person_stepping_onto_a_ghost_just_past_the_time_limit_gets_a_new_id(judge, rate):
    near = (14, 20, 34, 60)  # box IoU 0.67 with INSIDE, where A's mask stays
    backend, detector, session = start()
    for frame in range(15 * rate):
        if frame < 7 * rate:
            detector.detections = [person(INSIDE)]
        elif frame < 9 * rate:  # A left 2 s ago when B steps in
            detector.detections = []
        else:
            detector.detections = [person(near)]
        for track_id in session.handle["objects"]:
            backend.place(track_id, near if track_id else INSIDE)
        status = judge.update(frame / rate, session.update(None, frame / rate))
        assert not status["active"], frame / rate
    assert born(backend) == [0, 1] and backend.removed == [0]


def test_a_clock_stepping_back_keeps_the_time_limit(judge):
    backend, detector, session = start()
    detector.detections = [person(OUTSIDE)]
    times = [1000 + k * 0.5 for k in range(29)] + [1002.5 + k * 0.5 for k in range(30)]  # back 12 s at frame 29
    for frame, t in enumerate(times):
        if frame == 29:
            detector.detections = []  # the person left; the mask slid onto the background inside the zone
        if frame >= 29:
            backend.place(0, INSIDE)
        status = judge.update(t, session.update(None, t))
        assert not status["active"], t
    assert backend.removed == [0]


def test_an_update_that_fails_after_a_new_track_is_held_leaves_the_session_working(judge):
    drift = (20, 20, 40, 60)  # box IoU 1/3 with INSIDE
    backend, detector, session = start()
    add = backend.add_object

    def add_one(handle, bbox):
        if backend.added:
            raise RuntimeError("CUDA out of memory")  # SAM2 on the second new person; the worker keeps the session
        return add(handle, bbox)

    backend.add_object = add_one
    detector.detections = [person(INSIDE), person(OUTSIDE)]
    with pytest.raises(RuntimeError):
        session.update(None, 0.0)
    backend.add_object = add
    alarmed = False
    for t in range(1, 30):
        detector.detections = [] if t == 1 else [person(INSIDE)]  # YOLO misses once while the mask slides off
        if not backend.reanchored:
            backend.place(0, drift)
        alarmed = judge.update(float(t), session.update(None, float(t)))["active"] or alarmed
    assert alarmed


@pytest.mark.parametrize("first_miss", [(30, 20, 50, 60), (16, 20, 36, 60)])  # off the held box at once, or one update later
def test_a_ghost_whose_mask_left_its_place_goes_after_two_misses_at_one_update_a_second(judge, first_miss):
    # The person leaves just short of the threshold and the mask slides onto the background: a third miss alarms on an
    # empty zone, and a person stepping onto the ghost at the third update would take its ID and stay.
    ghost = (30, 20, 50, 60)  # still in the zone, no overlap with INSIDE
    backend, detector, session = start(confirm_frames=3)
    removed_at = None
    for frame in range(20):
        t = round(frame * 1.02, 2)
        detector.detections = [person(INSIDE)] if frame <= 9 else [person(ghost)] if frame >= 12 else []
        if frame > 9 and not removed_at:
            backend.place(0, first_miss if frame == 10 else ghost)
        status = judge.update(t, session.update(None, t))
        assert not status["active"], t
        if backend.removed and removed_at is None:
            removed_at = t
    assert removed_at == 11.22 and born(backend) == [0, 1]  # gone at the second miss; the newcomer is a new ID


def test_a_ghost_whose_mask_is_gone_goes_at_the_second_miss_though_both_misses_carry_one_timestamp():
    backend, detector, session = start()
    detector.detections = [person(INSIDE)]
    session.update(None, 9.18)
    detector.detections = []
    session.update(None, 11.22)  # first miss; the mask is still where the person stood
    backend.place(0, None)
    session.update(None, 11.22)  # the decoder repeated a timestamp; SAM2 hides the mask
    assert backend.removed == [0]


@pytest.mark.parametrize("shift", [0, 1])  # 1: B's own last box no longer matches the detection (box IoU 0.48)
def test_a_leavers_ghost_does_not_take_a_person_whose_own_mask_sam2_hides(judge, shift):
    backend, detector, session = start(confirm_frames=3)
    alarm = None
    for t in range(20):  # one update a second
        x = max(16, 22 + (8 - t) * 6) + (shift if t == 8 else 0)
        b = (x, 20, x + 20, 60)  # B walks to where A stood
        detector.detections = ([person(INSIDE)] if t < 8 else []) + [person(b)]  # A leaves at 8 s
        if t:
            if t <= 9:
                backend.place(0, INSIDE if t < 9 else (6, 20, 26, 60))  # A's mask stays one update, then slides
            backend.place(1, None if t == 9 else b)  # SAM2 hides B's mask for one update
        status = judge.update(float(t), session.update(None, float(t)))
        if status["active"] and alarm is None:
            alarm = (float(t), status["track_id"])
    assert 0 not in [track_id for track_id, _ in backend.reanchored] and backend.removed == [0]
    assert alarm == (17.0, 1)  # B's own stay, not A's


class FakeProcessor:
    def __init__(self):
        self.prompts = []

    def __call__(self, images, **kwargs):
        return SimpleNamespace(pixel_values=torch.ones(1, 3, 32, 32))

    def init_video_session(self, **kwargs):
        return Sam2VideoInferenceSession(**kwargs)

    def add_inputs_to_inference_session(self, session, *, frame_idx, obj_ids, input_boxes, **kwargs):
        self.prompts.append((frame_idx, obj_ids, input_boxes))
        session.obj_id_to_idx(obj_ids)
        session.point_inputs_per_obj[0][frame_idx] = {}


class FakeModel:
    def __init__(self):
        self.mask_decoder = torch.nn.Identity()

    def __call__(self, inference_session, frame_idx, frame):
        s = inference_session
        s.add_new_frame(frame, frame_idx)
        s.cache.cache_vision_features(frame_idx, {})
        s.frames_tracked_per_obj[0][frame_idx] = {}
        key = "cond_frame_outputs" if not s.output_dict_per_obj[0]["cond_frame_outputs"] else "non_cond_frame_outputs"
        s.output_dict_per_obj[0][key][frame_idx] = {}
        masks, _, _, logit = self.mask_decoder((
            torch.ones(1, 1, 1, 8, 8), torch.tensor([[[0.9]]]), torch.zeros(1, 1, 1, 2), torch.tensor(2.),
        ))
        return SimpleNamespace(object_score_logits=logit, pred_masks=masks[0])


@pytest.mark.parametrize("motion", [True, False])
def test_reanchor_opens_a_fresh_conditioning_session_under_the_same_id(motion):
    backend = Sam2Backend.__new__(Sam2Backend)
    backend.model, backend.processor = FakeModel(), FakeProcessor()
    backend.device, backend.dtype, backend.motion = "cpu", torch.float32, motion
    backend.window, backend.cache_size = 3, 1
    backend.side, backend.input_size = 32, 32
    handle = backend.create_session("camera")
    frame = np.zeros((32, 32, 3), np.uint8)
    backend.propagate(handle, frame)
    assert backend.add_object(handle, (0, 0, 8, 8)) == 0
    for _ in range(5):
        backend.propagate(handle, frame)
    before = handle.objects[0]
    backend.reanchor_object(handle, 0, (2, 4, 20, 30))
    after = handle.objects[0]
    assert after.session is not before.session and after.session.cache is handle.cache
    assert (after.motion is not None) == motion and (after.motion is not before.motion or not motion)
    # The box must be the new session's conditioning frame, not a forgettable non-conditioning one.
    assert list(after.session.output_dict_per_obj[0]["cond_frame_outputs"]) == [handle.frame_idx]
    assert backend.processor.prompts[-1] == (handle.frame_idx, 0, [[[2, 4, 20, 30]]])
    assert handle.next_id == 1 and list(handle.objects) == [0]
    assert [t.track_id for t in backend.propagate(handle, frame)] == [0]
