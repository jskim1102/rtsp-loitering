"""The detector way: YOLO alone, one ID per person kept by position."""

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


def _person(left, top=0):
    return Detection((left, top, left + 40, top + 100), 0.9, None)  # 40 wide, 100 tall


def _ids(tracks):
    return [track.track_id for track in tracks]


def test_a_hidden_person_keeps_the_id_until_the_keep_time_runs_out():
    detector, session = _session(keep_seconds=2.0)
    detector.detections = [_person(0)]
    assert _ids(session.update(None, 0.0)) == [0]
    detector.detections = []  # behind a partition
    assert session.update(None, 1.0) == []
    detector.detections = [_person(30, top=40)]  # stands up again, a little to the side and lower
    assert _ids(session.update(None, 1.9)) == [0]
    detector.detections = []
    assert session.update(None, 3.9) == []  # 2.0 s unseen: forgotten
    detector.detections = [_person(30, top=40)]
    assert _ids(session.update(None, 4.0)) == [1]


def test_a_newcomer_gets_a_new_id_and_the_others_keep_theirs():
    detector, session = _session()
    detector.detections = [_person(0)]
    session.update(None, 0.0)
    detector.detections = [_person(300), _person(2)]  # a second person far away, listed first
    tracks = session.update(None, 0.1)
    assert {track.track_id: track.bbox[0] for track in tracks} == {1: 300, 0: 2}
    assert [track.polygon for track in tracks] == [None, None]


def test_people_standing_close_do_not_swap_or_share_an_id():
    detector, session = _session()
    detector.detections = [_person(0), _person(50)]  # half a body height apart
    session.update(None, 0.0)
    detector.detections = [_person(54), _person(4)]  # both step right; listed the other way round
    assert {track.track_id: track.bbox[0] for track in session.update(None, 0.1)} == {1: 54, 0: 4}
    detector.detections = [_person(4)]  # one walks off: the other keeps its own ID
    assert _ids(session.update(None, 0.2)) == [0]


def test_someone_appearing_farther_than_a_body_height_is_a_new_person():
    detector, session = _session()
    detector.detections = [_person(0)]
    session.update(None, 0.0)
    detector.detections = [_person(101)]  # centers 101 px apart, bodies 100 px tall
    assert _ids(session.update(None, 0.1)) == [1]


def test_a_new_person_shows_after_the_confirm_frames():
    detector, session = _session(confirm_frames=3)
    detector.detections = [_person(0)]
    assert [len(session.update(None, i / 10)) for i in range(3)] == [0, 0, 1]


def test_reset_starts_over_and_close_ends_the_session():
    detector, session = _session()
    detector.detections = [_person(0)]
    session.update(None, 0.0)
    session.reset()
    assert _ids(session.update(None, 0.1)) == [0]
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.update(None, 0.2)
