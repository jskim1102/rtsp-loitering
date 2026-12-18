"""Discover people with YOLO and propagate each person's SAM2 mask."""

from __future__ import annotations

from itertools import combinations

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.tracking.detector import PolygonMask, YoloSegDetector
from app.tracking.sam2_backend import Sam2Backend

# A detection claims one track at this box IoU or more; an unclaimed track counts a miss.
CLAIM_IOU = 0.5
# A confident detection under this IoU with every unclaimed track is a new person; at or above it the track may have drifted.
NEW_TRACK_IOU = 0.1
NEW_TRACK_SCORE = 0.7
# Two tracks are one person when the smaller shape lies this much inside the other.
DUPLICATE_CONTAINMENT = 0.8
# Only a track a detection held this recently is put back on a person: an older one is a ghost, not a drift.
REANCHOR_MISSES = 2
# 1.5 s still covers the previous update at the slowest inference rate (one a second).
REANCHOR_SECONDS = 1.5


def _shape(polygon, bbox):
    # SAM2 masks, not boxes: a person standing in front of another has a box inside theirs but a separate mask.
    x0, y0, x1, y1 = bbox
    return PolygonMask(polygon or [(x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)])


def _inside(a, b):
    if not a.area or not b.area:
        return 0.0
    return a.intersection_area(b.pixels, b.x, b.y) / a.area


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
        # Or for this many seconds: at 2-3 updates a second 30 frames outlast the 10 s loitering threshold, 2 s never does.
        self.person_miss_seconds = float(config.get("person_miss_seconds", 2.0))
        self.misses: dict[int, int] = {}
        # Box of the detection that last held each track: a drifted mask leaves its person there, a neighbour stands elsewhere.
        self.anchors: dict[int, tuple] = {}
        self.held_at: dict[int, float] = {}
        self.confirmer = TrackConfirmer(
            int(config.get("confirm_frames", settings.TRACK_CONFIRM_FRAMES)),
            int(config.get("track_state_ttl_frames", 300)),
            self._remove,
        )

    def _remove(self, track_id):
        self.adapter.backend.remove_object(self.handle, track_id)
        self.misses.pop(track_id, None)
        self.anchors.pop(track_id, None)
        self.held_at.pop(track_id, None)

    def _hold(self, track_id, bbox, ts):
        self.anchors[track_id] = bbox
        self.held_at[track_id] = ts

    def _gone(self, track_id, count, ts, off_anchor=False):
        missed_for = ts - self.held_at.get(track_id, ts)
        # The time limit needs three misses in a row: two at the slowest inference rate (one a second) plus jitter pass 2 s with the person still there.
        # Two do once they span twice the limit: a third that far apart would keep a ghost past LOITER_SECONDS - LOITER_EXIT_GRACE_SEC.
        # Two also do when the mask is off the box it was held on: a person YOLO misses stays put, a ghost drifts.
        return (count >= self.person_miss_frames
                or count >= 3 and missed_for > self.person_miss_seconds
                or count >= 2 and missed_for > 2 * self.person_miss_seconds
                or count >= 2 and missed_for > self.person_miss_seconds and off_anchor)

    def update(self, frame, ts):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.frame_index += 1
        backend = self.adapter.backend
        # A clock that steps back would leave these in the future and switch the time limits off.
        self.held_at = {i: min(held, ts) for i, held in self.held_at.items()}
        # A track already past the limit goes before this frame's detections: a person stepping onto it now is someone else.
        for track_id in [i for i, count in self.misses.items() if self._gone(i, count, ts)]:
            self._remove(track_id)
        detections = self.adapter.detector.detect(frame)
        tracks = backend.propagate(self.handle, frame)
        # The detector's box is compared with the box around each SAM2 mask, so a box-only YOLO works too.
        boxes = {t.track_id: t.bbox for t in tracks}
        shapes = {t.track_id: _shape(t.polygon, t.bbox) for t in tracks}
        boxed = set()
        overlaps = {
            (index, track_id): _box_iou(detection.bbox, box)
            for index, detection in enumerate(detections)
            for track_id, box in boxes.items()
        }
        # Boxes of people standing close overlap (their masks did not): one detection claims one track, best first.
        claimed, matched = set(), set()
        for (index, track_id), overlap in sorted(overlaps.items(), key=lambda pair: -pair[1]):
            if overlap >= CLAIM_IOU and index not in matched and track_id not in claimed:
                matched.add(index)
                claimed.add(track_id)
                self._hold(track_id, detections[index].bbox, ts)
        reanchored = {}
        for index, detection in enumerate(detections):
            if index in matched or detection.score < NEW_TRACK_SCORE:
                continue
            overlap = {track_id: _box_iou(detection.bbox, box) for track_id, box in boxes.items()}
            # A claimed track has its own detection, so a neighbour may overlap it more than an unclaimed one.
            if any(value >= CLAIM_IOU for i, value in overlap.items() if i in claimed):
                continue  # a second box of a person a track holds
            # Only where a recently held track was last held: a person YOLO missed beside this detection has not drifted.
            # A live track SAM2 hides this frame (not in boxes) is the person's too.
            # A track held on the previous update is recent however slow the updates are.
            drifted = [i for i in self.anchors if i not in claimed and (i not in boxes or overlap[i] >= NEW_TRACK_IOU)
                       and (self.misses.get(i, 0) == 0
                            or self.misses.get(i, 0) <= REANCHOR_MISSES and ts - self.held_at[i] <= REANCHOR_SECONDS)
                       and _box_iou(detection.bbox, self.anchors[i]) >= CLAIM_IOU]
            if drifted:
                # The mask is sliding off this person: put the track back on the person instead of adding an ID.
                track_id = max(drifted, key=lambda i: overlap.get(i, 0.0))
                backend.reanchor_object(self.handle, track_id, detection.bbox)
                reanchored[track_id] = RawTrack(track_id, detection.bbox, detection.polygon, detection.score)
            elif all(value < NEW_TRACK_IOU for i, value in overlap.items() if i not in claimed):
                track_id = backend.add_object(self.handle, detection.bbox)
                self.confirmer.register(self.frame_index, track_id)
            else:
                continue
            # Later detections of this frame see this track, so one person cannot get a second ID now.
            boxes[track_id] = detection.bbox
            shapes[track_id] = _shape(detection.polygon, detection.bbox)
            if not detection.polygon:
                boxed.add(track_id)
            claimed.add(track_id)
            self._hold(track_id, detection.bbox, ts)
        # A mask still on the box its track was last held on: a miss there is YOLO's, the person has not moved.
        on_anchor = {i for i, anchor in self.anchors.items() if i in boxes and _box_iou(boxes[i], anchor) >= CLAIM_IOU}
        # D18: track-side misses are bookkeeping only. SAM2 owns the output masks and lifetime observations.
        # Every live object counts, so a frame where SAM2 hides a track's mask is still a miss.
        live = set(self.misses) | set(boxes)
        self.unmatched_tracks = live - claimed
        self.misses = {i: self.misses.get(i, 0) + 1 if i in self.unmatched_tracks else 0 for i in live}
        gone = {i for i, count in self.misses.items() if self._gone(i, count, ts, i not in on_anchor)}
        for a, b in combinations(sorted(shapes), 2):
            # A detection rectangle also holds whoever stands in front of or behind its person: it swallows only a mask no detection holds.
            if a in gone or b in gone or all(
                    _inside(shapes[x], shapes[y]) < DUPLICATE_CONTAINMENT
                    for x, y in ((a, b), (b, a)) if y not in boxed or x in boxed or x not in claimed):
                continue
            # Keep the track a detection confirms; the older ID wins only when detections do not decide.
            gone.add(a if b in claimed and a not in claimed else b)
        for track_id in gone:
            self._remove(track_id)
        # On its re-anchor frame a track is where its detection is, not where the drifted mask was.
        shown = [reanchored.pop(t.track_id, t) for t in tracks] + list(reanchored.values())
        return self.confirmer.observe(self.frame_index, [t for t in shown if t.track_id not in gone])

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
        self.anchors.clear()
        self.held_at.clear()
