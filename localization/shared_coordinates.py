"""Shared 3D geometry for C-UAS sensor calibration.

World origin: RGB camera/gimbal reference point.
Axes: +X right, +Y forward, +Z up. Units: meters.
All transforms require measured sensor poses before real use.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin


@dataclass(frozen=True)
class SensorPose:
    x: float
    y: float
    z: float
    yaw_deg: float = 0.0


def bearing_to_world_direction(
    local_azimuth_deg: float,
    sensor_yaw_deg: float,
) -> tuple[float, float]:
    """Horizontal unit direction in the gimbal world frame."""
    angle = radians(local_azimuth_deg + sensor_yaw_deg)
    return sin(angle), cos(angle)


def world_bearing_from_points(
    sensor: SensorPose,
    target_x: float,
    target_y: float,
    target_z: float,
) -> tuple[float, float]:
    """Azimuth and elevation from sensor to a known target point."""
    dx = target_x - sensor.x
    dy = target_y - sensor.y
    dz = target_z - sensor.z

    horizontal = hypot(dx, dy)

    if horizontal == 0 and dz == 0:
        raise ValueError("Target coincides with sensor")

    return (
        degrees(atan2(dx, dy)),
        degrees(atan2(dz, horizontal)),
    )


def intersect_horizontal_bearings(
    first: SensorPose,
    first_bearing_deg: float,
    second: SensorPose,
    second_bearing_deg: float,
) -> tuple[float, float]:
    """Intersect two horizontal rays in world XY coordinates.

    Angles are sensor-local. Requires nonparallel rays
    and intersections in front of both sensors.
    """
    ax, ay = bearing_to_world_direction(
        first_bearing_deg, first.yaw_deg
    )
    bx, by = bearing_to_world_direction(
        second_bearing_deg, second.yaw_deg
    )

    det = ax * by - ay * bx

    if abs(det) < 1e-8:
        raise ValueError("Bearing rays are parallel")

    dx = second.x - first.x
    dy = second.y - first.y

    first_distance = (dx * by - dy * bx) / det
    second_distance = (dx * ay - dy * ax) / det

    if first_distance < 0 or second_distance < 0:
        raise ValueError("Bearing rays do not intersect forward")

    return (
        first.x + first_distance * ax,
        first.y + first_distance * ay,
    )
