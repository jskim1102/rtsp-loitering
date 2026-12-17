"""Discover people with YOLO and propagate each person's SAM2 mask."""

from __future__ import annotations

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import TrackConfirmer
from app.tracking.detector import YoloSegDetector
from app.tracking.sam2_backend import Sam2Backend


def _box_iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


class SamuraiAdapter:
    name = "samurai"
    capabilities = {"concept_prompt": False}

    def __init__(self, *, config=None, backend=None, detector=None):
        self.config = dict(config or {})
        motion, _ = settings._env_bool("SAMURAI_MOTION", True)
        self.backend = backend if backend is not None else Sam2Backend(self.config, motion=motion)
        self.device = self.backend.device
        self.detector = detector if detector is not None else YoloSegDetector(
            model_name=self.config.get("model") or settings.DETECTOR_WEIGHTS or PRESET_MODELS[-1],  # yolo26x-seg.pt
            device=self.device,
            conf=self.config.get("detector_conf", settings.DETECTOR_CONF),
            imgsz=self.config.get("input_size", settings.TRACKER_INPUT_SIZE),
        )

    def create_session(self, camera_id, config):
        return _SamuraiSession(self, camera_id, self.config | config)


class _SamuraiSession:
    def __init__(self, adapter, camera_id, config):
        self.adapter = adapter
        self.camera_id = camera_id
        self.handle = adapter.backend.create_session(camera_id)
        self.frame_index = 0
        self.unmatched_tracks = set()
        # SAM2 keeps a mask alive after the person has left (it slides onto the background).
        # A track YOLO has not seen a person on for this many frames in a row is dropped.
        self.person_miss_frames = int(config.get("person_miss_frames", 30))
        self.misses: dict[int, int] = {}
        self.confirmer = TrackConfirmer(
            int(config.get("confirm_frames", settings.TRACK_CONFIRM_FRAMES)),
            int(config.get("track_state_ttl_frames", 300)),
            lambda track_id: adapter.backend.remove_object(self.handle, track_id),
        )

    def update(self, frame, ts):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.frame_index += 1
        detections = self.adapter.detector.detect(frame)
        tracks = self.adapter.backend.propagate(self.handle, frame)
        # The detector's box is compared with the box around each SAM2 mask, so a box-only YOLO works too.
        boxes = {t.track_id: t.bbox for t in tracks}
        overlaps = {
            (index, track_id): _box_iou(detection.bbox, box)
            for index, detection in enumerate(detections)
            for track_id, box in boxes.items()
        }
        # Boxes of people standing close overlap (their masks did not): one detection claims one track, best first.
        claimed, matched = set(), set()
        for (index, track_id), overlap in sorted(overlaps.items(), key=lambda pair: -pair[1]):
            if overlap >= 0.5 and index not in matched and track_id not in claimed:
                matched.add(index)
                claimed.add(track_id)
        self.unmatched_tracks = set(boxes) - claimed
        # D18: track-side misses are bookkeeping only. SAM2 owns the output masks and lifetime observations.
        for index, detection in enumerate(detections):
            # A claimed track has its own detection, so a neighbour may overlap it more than an unclaimed one.
            if index not in matched and detection.score >= 0.7 and all(
                overlaps[index, track_id] < (0.5 if track_id in claimed else 0.1) for track_id in boxes
            ):
                track_id = self.adapter.backend.add_object(self.handle, detection.bbox)
                self.confirmer.register(self.frame_index, track_id)
        self.misses = {i: self.misses.get(i, 0) + 1 if i in self.unmatched_tracks else 0 for i in boxes}
        gone = {i for i, count in self.misses.items() if count >= self.person_miss_frames}
        for track_id in gone:
            self.adapter.backend.remove_object(self.handle, track_id)
        return self.confirmer.observe(self.frame_index, [t for t in tracks if t.track_id not in gone])

    def reset(self):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.close()
        self.handle = self.adapter.backend.create_session(self.camera_id)
        self.frame_index = 0

    def close(self):
        if self.handle is not None:
            self.adapter.backend.close(self.handle)
            self.handle = None
        self.confirmer.reset()
        self.unmatched_tracks.clear()
        self.misses.clear()
