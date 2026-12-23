"""Find people with YOLO alone and keep each person's ID by where they stand. No tracking model."""

from __future__ import annotations

from math import hypot

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.tracking.detector import YoloSegDetector, _auto_device

# A detection continues the ID of the nearest person within one body height.
_REACH = 1.0
# Someone unseen on the previous frame links only if their box fits this much better (body heights): a passer-by covers them.
_HIDDEN = 0.05
# A box this much inside another box is the same person boxed twice (e.g. upper body and whole body).
_SAME_PERSON = 0.8


def _gap(a, b) -> float:
    """Distance between two box centers, in heights of the taller box."""
    height = max(a[3] - a[1], b[3] - b[1], 1)
    return hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2 / height


def _misfit(a, b) -> float:
    """Mean distance of the four box edges, in heights of the taller box: place and size together."""
    return sum(abs(a[i] - b[i]) for i in range(4)) / 4 / max(a[3] - a[1], b[3] - b[1], 1)


def _area(box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _containment(a, b) -> float:
    """Overlap of two boxes as a share of the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


class DetectorAdapter:
    name = "detector"
    capabilities = {"concept_prompt": False}

    def __init__(self, *, config=None, detector=None):
        self.config = dict(config or {})
        self.device = _auto_device(str(self.config.get("device") or ""))
        self.detector = detector if detector is not None else YoloSegDetector(
            model_name=settings.DETECTOR_WEIGHTS or PRESET_MODELS[-1],  # yolo26x-seg.pt
            device=self.device,
            conf=settings.DETECTOR_CONF,
            imgsz=settings.DETECTOR_INPUT_SIZE,
        )

    def create_session(self, camera_id, config):
        return _DetectorSession(self, self.config | config)


class _DetectorSession:
    def __init__(self, adapter, config):
        self.adapter = adapter
        self.config = config
        # A hidden person keeps the ID this long. The loitering stay ends after the same time, so longer is useless.
        self.keep_seconds = float(config.get("keep_seconds", settings.LOITER_EXIT_GRACE_SEC))
        self.closed = False
        self.reset()

    def update(self, frame, ts):
        if self.closed:
            raise RuntimeError("tracker session is closed")
        self.frame_index += 1
        detections = self.adapter.detector.detect(frame)
        # A person boxed twice must not get two IDs: the outer (larger, then higher-score) box stays, before any ID is linked.
        kept: list[int] = []
        for index in sorted(range(len(detections)), key=lambda i: (-_area(detections[i].bbox), -detections[i].score)):
            if all(_containment(detections[index].bbox, detections[other].bbox) < _SAME_PERSON for other in kept):
                kept.append(index)
        # Best fitting pair first, and one detection per person: a neighbour never takes over an ID. Kept boxes link first.
        # A person on the move is also compared with where the walk was taking them.
        pairs = []
        for track_id, (bbox, seen_at, (vx, vy), _) in self.people.items():
            hidden = seen_at != self.last_ts
            dx, dy = (0, 0) if hidden else (vx * (ts - seen_at), vy * (ts - seen_at))
            ahead = (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)
            for index, detection in enumerate(detections):
                if _gap(detection.bbox, bbox) <= _REACH:
                    misfit = min(_misfit(detection.bbox, bbox), _misfit(detection.bbox, ahead)) + _HIDDEN * hidden
                    pairs.append((index not in kept, misfit, index, track_id))
        pairs.sort()
        linked: dict[int, int] = {}
        for _, _, index, track_id in pairs:
            if index not in linked and track_id not in linked.values():
                linked[index] = track_id
        for index, track_id in linked.items():
            if index not in kept:
                outer = next(k for k in kept if _containment(detections[index].bbox, detections[k].bbox) >= _SAME_PERSON)
                # A younger second ID of the outer box's person goes now (its last box would take the person back when the
                # outer box is missed); any other ID, e.g. a far person hidden behind a passer-by, just ages out unrefreshed.
                # That ID's last box must touch the outer box: a neighbour YOLO missed this frame is merely in reach.
                # And it must have first appeared on that person: someone first seen apart is another person, covered now.
                if outer in linked and linked[outer] in self.people[track_id][3] and (
                    _containment(self.people[track_id][0], detections[outer].bbox) > 0
                ):
                    del self.people[track_id]
        seen = []
        for index in sorted(kept):
            detection = detections[index]
            track_id = linked.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                born_on = {i for i, person in self.people.items() if _containment(person[0], detection.bbox) > 0}
            else:
                born_on = self.people[track_id][3]
            self.people[track_id] = (detection.bbox, ts, self._velocity(track_id, detection.bbox, ts), born_on)
            seen.append(RawTrack(track_id, detection.bbox, detection.polygon, detection.score))
        for track_id in [i for i, (_, seen_at, *_) in self.people.items() if ts - seen_at >= self.keep_seconds]:
            del self.people[track_id]
        self.last_ts = ts
        return self.confirmer.observe(self.frame_index, seen)

    def _velocity(self, track_id, box, ts):
        """Pixels per second of the box center, averaged with the earlier speed because boxes jitter."""
        old, seen_at, (vx, vy), _ = self.people.get(track_id, (box, ts, (0.0, 0.0), None))
        if ts <= seen_at:
            return vx, vy
        x, y = ((box[i] + box[i + 2] - old[i] - old[i + 2]) / 2 / (ts - seen_at) for i in (0, 1))
        return (vx + x) / 2, (vy + y) / 2

    def reset(self):
        if self.closed:
            raise RuntimeError("tracker session is closed")
        # id -> (last box, last seen, velocity, older IDs its first box touched)
        self.people: dict[int, tuple[tuple[int, int, int, int], float, tuple[float, float], set[int]]] = {}
        self.last_ts: float | None = None
        self.next_id = 0
        self.frame_index = 0
        self.confirmer = TrackConfirmer(
            int(self.config.get("confirm_frames", settings.TRACK_CONFIRM_FRAMES)),
            int(self.config.get("track_state_ttl_frames", 300)),
            lambda track_id: self.people.pop(track_id, None),
        )

    def close(self):
        self.closed = True
        self.people.clear()
