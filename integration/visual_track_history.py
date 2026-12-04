"""Timestamped RGB tracking history for trajectory prediction.

Coordinates are normalized image positions.
This module does not predict trajectories or control hardware.
"""

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrackPoint:
    timestamp_sec: float
    center_x: float
    center_y: float
    confidence: float


class VisualTrackHistory:
    def __init__(self, max_points=30, stale_after_sec=3.0):
        if max_points < 2 or stale_after_sec <= 0:
            raise ValueError("Invalid tracking configuration")

        self.max_points = max_points
        self.stale_after_sec = stale_after_sec
        self._tracks = {}

    def update(
        self,
        track_id,
        timestamp_sec,
        center_x,
        center_y,
        confidence,
    ):
        if (
            not isinstance(track_id, int)
            or isinstance(track_id, bool)
            or track_id < 0
        ):
            raise ValueError("A valid ByteTrack ID is required")

        values = (
            timestamp_sec, center_x,
            center_y, confidence
        )

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in values
        ):
            raise ValueError("Nonfinite tracking observation")

        if timestamp_sec < 0:
            raise ValueError("Negative timestamp")

        if not (
            0 <= center_x <= 1
            and 0 <= center_y <= 1
            and 0 <= confidence <= 1
        ):
            raise ValueError("Normalized values out of range")

        history = self._tracks.setdefault(
            track_id,
            deque(maxlen=self.max_points),
        )

        if history and timestamp_sec <= history[-1].timestamp_sec:
            raise ValueError("Track timestamps must increase")

        point = TrackPoint(
            float(timestamp_sec),
            float(center_x),
            float(center_y),
            float(confidence),
        )

        history.append(point)
        return point

    def history(self, track_id):
        return list(self._tracks.get(track_id, ()))

    def active_tracks(self, now_sec):
        if not math.isfinite(now_sec):
            raise ValueError("Invalid current timestamp")

        return {
            track_id: list(points)
            for track_id, points in self._tracks.items()
            if (
                0 <= now_sec - points[-1].timestamp_sec
                <= self.stale_after_sec
            )
        }

    def prune(self, now_sec):
        active = self.active_tracks(now_sec)
        removed = set(self._tracks) - set(active)

        for track_id in removed:
            del self._tracks[track_id]

        return removed
