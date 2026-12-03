"""Offline asymmetric sensor fusion policy.

Angles must already be expressed in the same calibrated reference
frame. This module does NOT control physical hardware.
"""

from dataclasses import dataclass


def angle_difference(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


@dataclass
class SensorObservation:
    healthy: bool
    detected: bool
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    confirmed: bool = False


@dataclass
class FusionDecision:
    mode: str
    azimuth_deg: float | None
    elevation_deg: float | None
    cue_eligible: bool
    reason: str


def decide(acoustic, thermal, max_disagreement=15.0):
    acoustic_valid = (
        acoustic.healthy
        and acoustic.detected
        and acoustic.confirmed
        and acoustic.azimuth_deg is not None
    )

    thermal_valid = (
        thermal.healthy
        and thermal.detected
        and thermal.confirmed
        and thermal.azimuth_deg is not None
    )

    if acoustic_valid and thermal_valid:
        delta = abs(angle_difference(
            acoustic.azimuth_deg,
            thermal.azimuth_deg,
        ))

        if delta > max_disagreement:
            return FusionDecision(
                "DISAGREEMENT",
                None,
                None,
                False,
                f"Sensor bearings differ by {delta:.1f} degrees",
            )

        # Thermal supplies image-aligned direction and elevation.
        # Acoustic provides independent corroboration.
        return FusionDecision(
            "COOPERATIVE",
            thermal.azimuth_deg,
            thermal.elevation_deg,
            True,
            "Associated acoustic and thermal observations",
        )

    if thermal_valid:
        return FusionDecision(
            "THERMAL_ONLY",
            thermal.azimuth_deg,
            thermal.elevation_deg,
            True,
            "Thermal track independently confirmed",
        )

    if acoustic_valid:
        return FusionDecision(
            "ACOUSTIC_ONLY",
            acoustic.azimuth_deg,
            None,
            True,
            "Acoustic bearing available for search cue",
        )

    return FusionDecision(
        "HOLD",
        None,
        None,
        False,
        "No confirmed sensor observation",
    )
