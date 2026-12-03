"""Drone-detection supervision for the acoustic bearing tracker."""

from dataclasses import dataclass

from localization.bearing_tracker import BearingTracker


@dataclass
class SupervisedResult:
    timestamp: float
    state: str
    bearing_deg: float | None
    command_allowed: bool
    reason: str


class DetectionAwareTracker:
    def __init__(self, threshold=0.5, coast_seconds=2.0):
        self.threshold = threshold
        self.coast_seconds = coast_seconds
        self.tracker = BearingTracker()
        self.last_detection_time = None
        self.has_track = False
        self.lost = False

    def update(self, timestamp, probability, bearing):
        detected = probability >= self.threshold

        if detected:
            if self.lost:
                # Start fresh acquisition; do not instantly
                # steer toward a newly detected direction.
                self.tracker.reset()
                self.last_detection_time = None
                self.has_track = False
                self.lost = False

            result = self.tracker.update(timestamp, bearing)
            self.last_detection_time = timestamp

            if result.state == "TRACKING":
                self.has_track = True

            allowed = bool(
                result.command_allowed
                and result.state == "TRACKING"
            )

            return SupervisedResult(
                timestamp,
                result.state,
                result.tracked_bearing,
                allowed,
                result.reason,
            )

        # Negative classification: never authorize steering.
        self.tracker.update(timestamp, None)

        if not self.has_track:
            return SupervisedResult(
                timestamp, "ACQUIRING",
                None, False, "Drone not confirmed"
            )

        elapsed = timestamp - self.last_detection_time

        if elapsed >= self.coast_seconds:
            self.lost = True
            self.tracker.reset()

            return SupervisedResult(
                timestamp, "LOST",
                None, False, "Drone detection timed out"
            )

        if self.lost:
            return SupervisedResult(
                timestamp, "LOST",
                None, False, "Awaiting new detection"
            )

        return SupervisedResult(
            timestamp, "COASTING",
            self.tracker.bearing,
            False, "Temporarily undetected"
        )
