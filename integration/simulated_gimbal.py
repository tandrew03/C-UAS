"""Simulation-only gimbal controller.

No serial, GPIO, network, or physical motor interface.
Only explicitly authorized, calibrated cues may change
the simulated pointing direction.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GimbalState:
    pan_deg: float
    tilt_deg: float
    mode: str


class SimulatedGimbal:
    def __init__(
        self,
        pan_min=-90.0,
        pan_max=90.0,
        tilt_min=-30.0,
        tilt_max=60.0,
    ):
        if not (pan_min < pan_max and tilt_min < tilt_max):
            raise ValueError("Invalid gimbal limits")

        self.pan_min = pan_min
        self.pan_max = pan_max
        self.tilt_min = tilt_min
        self.tilt_max = tilt_max

        self.pan_deg = 0.0
        self.tilt_deg = 0.0
        self.mode = "IDLE"

    def state(self):
        return GimbalState(
            self.pan_deg,
            self.tilt_deg,
            self.mode,
        )

    def cue(
        self,
        pan_deg,
        tilt_deg,
        *,
        calibrated=False,
        authorized=False,
    ):
        """Accept a synthetic calibrated cue; never move hardware."""

        if not calibrated or not authorized:
            self.mode = "INHIBITED"
            return False

        values = (pan_deg, tilt_deg)

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in values
        ):
            self.mode = "INHIBITED"
            return False

        if not (
            self.pan_min <= pan_deg <= self.pan_max
            and self.tilt_min <= tilt_deg <= self.tilt_max
        ):
            self.mode = "INHIBITED"
            return False

        self.pan_deg = float(pan_deg)
        self.tilt_deg = float(tilt_deg)
        self.mode = "SIMULATED_CUE"
        return True

    def hold(self):
        self.mode = "HOLD"
        return self.state()
