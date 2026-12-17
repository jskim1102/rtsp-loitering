"""Find people with YOLO alone and keep each person's ID by where they stand. No tracking model."""

from __future__ import annotations

from math import hypot

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.tracking.detector import YoloSegDetector, _auto_device

# A detection continues the ID of the nearest person within one body height.
_REACH = 1.0


def _gap(a, b) -> float:
    """Distance between two box centers, in heights of the taller box."""
    height = max(a[3] - a[1], b[3] - b[1], 1)
    return hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2 / height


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
        # Nearest pair first, and one detection per person: a neighbour never takes over an ID.
        pairs = sorted(
            (gap, index, track_id)
            for index, detection in enumerate(detections)
            for track_id, (bbox, _) in self.people.items()
            if (gap := _gap(detection.bbox, bbox)) <= _REACH
        )
        linked: dict[int, int] = {}
        for _, index, track_id in pairs:
            if index not in linked and track_id not in linked.values():
                linked[index] = track_id
        seen = []
        for index, detection in enumerate(detections):
            track_id = linked.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            self.people[track_id] = (detection.bbox, ts)
            seen.append(RawTrack(track_id, detection.bbox, detection.polygon, detection.score))
        for track_id in [i for i, (_, seen_at) in self.people.items() if ts - seen_at >= self.keep_seconds]:
            del self.people[track_id]
        return self.confirmer.observe(self.frame_index, seen)

    def reset(self):
        if self.closed:
            raise RuntimeError("tracker session is closed")
        self.people: dict[int, tuple[tuple[int, int, int, int], float]] = {}  # id -> (last box, last seen)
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
