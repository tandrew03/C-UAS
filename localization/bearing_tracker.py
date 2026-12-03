"""Reliability-aware acoustic bearing tracker."""

from collections import deque
from dataclasses import dataclass
import math


def angular_delta(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def circular_mean(angles):
    x = sum(math.sin(math.radians(a)) for a in angles)
    y = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(x, y))


@dataclass
class TrackingResult:
    timestamp: float
    raw_bearing: float | None
    tracked_bearing: float | None
    state: str
    command_allowed: bool
    reason: str


class BearingTracker:
    def __init__(
        self,
        acquire_count=3,
        acquire_spread=12.0,
        max_jump=25.0,
        alpha=0.3,
        max_rejections=3,
        lost_after=10.0,
    ):
        self.acquire_count = acquire_count
        self.acquire_spread = acquire_spread
        self.max_jump = max_jump
        self.alpha = alpha
        self.max_rejections = max_rejections
        self.lost_after = lost_after

        self.state = "ACQUIRING"
        self.history = deque(maxlen=acquire_count)
        self.bearing = None
        self.rejections = 0
        self.last_accepted_time = None
        self.last_timestamp = None

    def reset(self):
        self.state = "ACQUIRING"
        self.history.clear()
        self.bearing = None
        self.rejections = 0
        self.last_accepted_time = None
        self.last_timestamp = None

    def update(self, timestamp, bearing):
        timestamp = float(timestamp)

        if self.last_timestamp is not None:
            if timestamp <= self.last_timestamp:
                raise ValueError("Timestamps must increase")

        self.last_timestamp = timestamp

        if bearing is not None:
            bearing = float(bearing)
            if not math.isfinite(bearing):
                bearing = None

        if self.state in ("TRACKING", "REACQUIRE"):
            if (
                self.last_accepted_time is not None
                and timestamp - self.last_accepted_time
                >= self.lost_after
            ):
                self.state = "LOST"
                self.history.clear()
                self.bearing = None

        if self.state == "LOST":
            return self._result(
                timestamp, bearing, False, "Target lost"
            )

        if self.state == "ACQUIRING":
            if bearing is None:
                self.history.clear()
                return self._result(
                    timestamp, bearing, False, "No bearing"
                )

            self.history.append(bearing)

            if len(self.history) == self.acquire_count:
                candidate = circular_mean(self.history)
                spread = max(
                    abs(angular_delta(a, candidate))
                    for a in self.history
                )

                if spread <= self.acquire_spread:
                    self.bearing = candidate
                    self.state = "TRACKING"
                    self.last_accepted_time = timestamp
                    return self._result(
                        timestamp, bearing, True, "Acquired"
                    )

            return self._result(
                timestamp, bearing, False, "Acquiring"
            )

        if bearing is None:
            return self._result(
                timestamp, bearing, False, "No bearing"
            )

        jump = abs(angular_delta(bearing, self.bearing))

        if self.state == "REACQUIRE":
            # No unconfirmed new steering commands.
            return self._result(
                timestamp, bearing, False, "Needs confirmation"
            )

        if jump > self.max_jump:
            self.rejections += 1

            if self.rejections >= self.max_rejections:
                self.state = "REACQUIRE"
                reason = "Reacquisition required"
            else:
                reason = "Bearing jump rejected"

            return self._result(
                timestamp, bearing, False, reason
            )

        self.rejections = 0
        self.bearing = (
            self.bearing
            + self.alpha * angular_delta(bearing, self.bearing)
        ) % 360.0
        self.last_accepted_time = timestamp

        return self._result(
            timestamp, bearing, True, "Tracking"
        )

    def confirm_reacquisition(self, timestamp, bearing):
        """Explicit confirmation from an external sensor or operator."""
        if self.state != "REACQUIRE":
            raise RuntimeError("Not awaiting reacquisition")

        timestamp = float(timestamp)
        bearing = float(bearing)

        if not math.isfinite(bearing):
            raise ValueError("Invalid confirmed bearing")

        if timestamp < self.last_timestamp:
            raise ValueError("Confirmation timestamp is stale")

        self.bearing = bearing % 360.0
        self.last_accepted_time = timestamp
        self.last_timestamp = timestamp
        self.rejections = 0
        self.history.clear()
        self.state = "TRACKING"

        return self._result(
            timestamp, bearing, True, "Externally confirmed"
        )

    def _result(self, timestamp, raw, allowed, reason):
        return TrackingResult(
            timestamp=timestamp,
            raw_bearing=raw,
            tracked_bearing=self.bearing,
            state=self.state,
            command_allowed=allowed,
            reason=reason,
        )
