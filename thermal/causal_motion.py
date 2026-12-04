"""Causal thermal motion tracking for streaming 160x120 frames.

This is a motion-candidate detector, not a drone classifier.
It does not inspect future frames or authorize PTZ movement.
"""

import cv2
import numpy as np

from thermal.temporal_tracker import (
    Track,
    candidates_from_residual,
    MAX_STEP,
    MAX_MISSES,
)


class CausalThermalTracker:
    def __init__(
        self,
        threshold=60,
        warmup=15,
        background_alpha=0.02,
    ):
        self.threshold = threshold
        self.warmup = warmup
        self.background_alpha = background_alpha

        self.background = None
        self.frame_index = 0
        self.active = []
        self.next_id = 1

    def update(self, frame):
        """Process one frame and return current motion candidates."""
        frame = np.asarray(frame, dtype=np.float32)

        if frame.shape != (120, 160):
            raise ValueError(
                f"Expected (120, 160), got {frame.shape}"
            )

        if not np.isfinite(frame).all():
            raise ValueError("Frame contains non-finite values")

        index = self.frame_index
        self.frame_index += 1

        if self.background is None:
            self.background = frame.copy()

        if index < self.warmup:
            cv2.accumulateWeighted(
                frame, self.background, 0.15
            )
            return {
                "frame_index": index,
                "ready": False,
                "motion_detected": False,
                "tracks": [],
            }

        drift = float(np.median(frame - self.background))
        residual = frame - self.background - drift

        detections = candidates_from_residual(
            residual, self.threshold
        )

        pairs = []

        for ti, track in enumerate(self.active):
            for di, detection in enumerate(detections):
                distance = np.hypot(
                    track.x - detection["x"],
                    track.y - detection["y"],
                )
                if distance <= MAX_STEP:
                    pairs.append((distance, ti, di))

        used_tracks = set()
        used_detections = set()

        for _, ti, di in sorted(pairs):
            if ti in used_tracks or di in used_detections:
                continue

            self.active[ti].update(
                detections[di], index
            )
            used_tracks.add(ti)
            used_detections.add(di)

        for ti, track in enumerate(self.active):
            if ti not in used_tracks:
                track.misses += 1

        for di, detection in enumerate(detections):
            if di not in used_detections:
                self.active.append(
                    Track(self.next_id, detection, index)
                )
                self.next_id += 1

        confirmed = [
            {
                "track_id": track.id,
                "x": float(track.x),
                "y": float(track.y),
                "hits": track.hits,
            }
            for track in self.active
            if track.confirmed and track.last == index
        ]

        self.active = [
            track for track in self.active
            if track.misses <= MAX_MISSES
        ]

        stable = (
            residual <= self.threshold
        ).astype(np.uint8)

        cv2.accumulateWeighted(
            frame - drift,
            self.background,
            self.background_alpha,
            mask=stable,
        )

        return {
            "frame_index": index,
            "ready": True,
            "motion_detected": bool(confirmed),
            "tracks": confirmed,
        }
