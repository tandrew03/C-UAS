"""Synthetic geometry tests, not physical calibration."""

import math
import pytest

from localization.shared_coordinates import (
    SensorPose,
    bearing_to_world_direction,
    world_bearing_from_points,
    intersect_horizontal_bearings,
)


def test_gimbal_centered_bearing():
    gimbal = SensorPose(0, 0, 0)
    az, el = world_bearing_from_points(
        gimbal, 10, 10, 0
    )

    assert az == pytest.approx(45)
    assert el == pytest.approx(0)


def test_sensor_yaw():
    direction = bearing_to_world_direction(0, 90)

    assert direction[0] == pytest.approx(1)
    assert direction[1] == pytest.approx(0, abs=1e-9)


def test_two_sensor_intersection():
    first = SensorPose(-2, 0, 0)
    second = SensorPose(2, 0, 0)

    # Synthetic target at (0, 10).
    left_angle = math.degrees(math.atan2(2, 10))
    right_angle = math.degrees(math.atan2(-2, 10))

    x, y = intersect_horizontal_bearings(
        first, left_angle,
        second, right_angle,
    )

    assert x == pytest.approx(0, abs=1e-8)
    assert y == pytest.approx(10, abs=1e-8)


def test_parallel_bearings_rejected():
    with pytest.raises(ValueError):
        intersect_horizontal_bearings(
            SensorPose(-2, 0, 0), 0,
            SensorPose(2, 0, 0), 0,
        )


def test_coincident_target_rejected():
    with pytest.raises(ValueError):
        world_bearing_from_points(
            SensorPose(0, 0, 0), 0, 0, 0
        )
