"""Validated trajectory prediction exchange format.

Coordinates are normalized RGB image positions.
This module does not estimate, extrapolate, or invent a path.
"""

from dataclasses import asdict, dataclass
import math


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True)
class PredictedPoint:
    timestamp_sec: float
    center_x: float
    center_y: float
    uncertainty_radius: float | None = None

    def __post_init__(self):
        if not finite_number(self.timestamp_sec):
            raise ValueError("Invalid prediction timestamp")
        if self.timestamp_sec < 0:
            raise ValueError("Negative timestamp")

        for value in (self.center_x, self.center_y):
            if not finite_number(value) or not 0 <= value <= 1:
                raise ValueError("Invalid predicted position")

        if self.uncertainty_radius is not None:
            if (
                not finite_number(self.uncertainty_radius)
                or self.uncertainty_radius < 0
            ):
                raise ValueError("Invalid uncertainty radius")


@dataclass(frozen=True)
class TrajectoryPrediction:
    track_id: int
    generated_at_sec: float
    model_name: str
    points: tuple[PredictedPoint, ...]
    coordinate_frame: str = "basler_rgb_pixel_normalized"

    def __post_init__(self):
        if (
            not isinstance(self.track_id, int)
            or isinstance(self.track_id, bool)
            or self.track_id < 0
        ):
            raise ValueError("Invalid track ID")

        if (
            not finite_number(self.generated_at_sec)
            or self.generated_at_sec < 0
        ):
            raise ValueError("Invalid generation timestamp")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Prediction model must be identified")

        if self.coordinate_frame != "basler_rgb_pixel_normalized":
            raise ValueError("Unsupported coordinate frame")

        if not self.points:
            raise ValueError("Prediction must contain future points")

        previous_time = self.generated_at_sec

        for point in self.points:
            if not isinstance(point, PredictedPoint):
                raise ValueError("Invalid predicted point")

            if point.timestamp_sec <= previous_time:
                raise ValueError(
                    "Prediction times must be strictly increasing and future"
                )

            previous_time = point.timestamp_sec

    def as_payload(self):
        return asdict(self)
