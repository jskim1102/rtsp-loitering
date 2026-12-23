"""Per-camera loitering decisions from tracker masks and capture timestamps."""

from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from app import config
from app.tracking.base import Track
from app.tracking.detector import PolygonMask


class LoiteringStatus(TypedDict):
    active: bool
    started_at: float | None
    track_id: int | None
    dwell: dict[int, float]


@dataclass
class _Stay:
    entered_at: float
    missing_since: float | None = None


def _zone_mask(points, width: int, height: int) -> np.ndarray:
    """Fill pixels whose centers lie inside the normalized polygon (even–odd rule)."""
    vertices = np.asarray(points, dtype=np.float64) * (width, height)
    x1, y1 = vertices.T
    x2, y2 = np.roll(vertices, -1, axis=0).T
    mask = np.zeros((height, width), np.uint8)
    for row in range(height):
        y = row + 0.5
        edges = (y1 > y) != (y2 > y)
        crossings = x1[edges] + (y - y1[edges]) * (x2[edges] - x1[edges]) / (y2[edges] - y1[edges])
        columns = np.ceil(np.sort(crossings) - 0.5).astype(int)
        for left, right in columns.reshape(-1, 2):
            mask[row, left:right] = 1
    return mask


class LoiteringDetector:
    def __init__(self, points, frame_w: int, frame_h: int):
        self.zone = _zone_mask(points, frame_w, frame_h)
        self.stays: dict[int, _Stay] = {}
        self.started_at: float | None = None
        self.track_id: int | None = None
        self.last_capture: float | None = None

    def _coverage(self, track: Track) -> float:
        zone = self.zone
        if track.polygon and len(track.polygon) >= 3:
            person = PolygonMask(track.polygon)
            return person.intersection_area(zone) / person.area if person.area else 0.0

        left, top, right, bottom = track.bbox
        if right <= left or bottom <= top:
            return 0.0
        # Tracker boxes have exclusive right and bottom edges.
        inside = zone[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        return np.count_nonzero(inside) / ((right - left) * (bottom - top))

    def update(self, captured_at: float, tracks: list[Track]) -> LoiteringStatus:
        if self.last_capture is not None and captured_at < self.last_capture:
            if self.last_capture - captured_at < config.LOITER_EXIT_GRACE_SEC:
                # capture.py re-anchors its clock by up to 0.25 s; the people are still there.
                captured_at = self.last_capture
            else:
                self.stays.clear()  # the stream restarted
        self.last_capture = captured_at
        coverage = {track.track_id: self._coverage(track) for track in tracks}
        for track_id, stay in list(self.stays.items()):
            seen = track_id in coverage
            if seen and coverage[track_id] == 0:
                del self.stays[track_id]  # in view outside the zone: they left, only a lost person gets the grace
                continue
            if not seen and stay.missing_since is None:
                stay.missing_since = captured_at
            if stay.missing_since is not None:
                if captured_at - stay.missing_since >= config.LOITER_EXIT_GRACE_SEC:
                    del self.stays[track_id]
                elif seen:
                    stay.missing_since = None

        # Finish the previous event before admitting arrivals on this same frame.
        if not self.stays:
            self.started_at = self.track_id = None
        for track_id, ratio in coverage.items():
            if track_id not in self.stays and ratio > 0 and ratio >= config.LOITER_INSIDE_RATIO:
                self.stays[track_id] = _Stay(captured_at)

        if self.stays and self.started_at is None:
            latest = max(self.stays, key=lambda key: (self.stays[key].entered_at, -key))
            due = self.stays[latest].entered_at + config.LOITER_SECONDS
            if captured_at >= due:
                self.started_at = due
                self.track_id = latest
        return {
            "active": self.started_at is not None,
            "started_at": self.started_at,
            "track_id": self.track_id,
            "dwell": {key: captured_at - stay.entered_at for key, stay in self.stays.items()},
        }
