"""Timestamp and coordinate-frame validation for offline fusion."""

from dataclasses import dataclass

from fusion.asymmetric_fusion import (
    SensorObservation,
    FusionDecision,
    decide,
)

MAX_AGE_SEC = 0.5


@dataclass
class TimedObservation:
    timestamp_sec: float
    healthy: bool
    detected: bool
    confirmed: bool = False
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    coordinate_frame: str = "unknown"


def fuse_at(
    now_sec: float,
    acoustic: TimedObservation | None,
    thermal: TimedObservation | None,
    max_age_sec: float = MAX_AGE_SEC,
) -> FusionDecision:
    """Make a decision at a common timestamp.

    Input timestamps must already share a common time origin.
    """

    if max_age_sec < 0:
        raise ValueError("max_age_sec cannot be negative")

    def fresh(obs):
        return (
            obs is not None
            and obs.healthy
            and 0 <= now_sec - obs.timestamp_sec <= max_age_sec
        )

    a_fresh = fresh(acoustic)
    t_fresh = fresh(thermal)

    a_valid = (
        a_fresh
        and acoustic.detected
        and acoustic.confirmed
        and acoustic.azimuth_deg is not None
    )

    t_valid = (
        t_fresh
        and thermal.detected
        and thermal.confirmed
        and thermal.azimuth_deg is not None
    )

    # Never compare angles expressed in different coordinate frames.
    if a_valid and t_valid:
        if (
            acoustic.coordinate_frame == "unknown"
            or thermal.coordinate_frame == "unknown"
            or acoustic.coordinate_frame != thermal.coordinate_frame
        ):
            return FusionDecision(
                mode="UNCALIBRATED",
                azimuth_deg=None,
                elevation_deg=None,
                cue_eligible=False,
                reason="Bearings have incompatible coordinate frames",
            )

    a = SensorObservation(
        healthy=a_fresh,
        detected=bool(a_valid),
        confirmed=bool(a_valid),
        azimuth_deg=(
            acoustic.azimuth_deg if a_valid else None
        ),
    )

    t = SensorObservation(
        healthy=t_fresh,
        detected=bool(t_valid),
        confirmed=bool(t_valid),
        azimuth_deg=(
            thermal.azimuth_deg if t_valid else None
        ),
        elevation_deg=(
            thermal.elevation_deg if t_valid else None
        ),
    )

    return decide(a, t)
