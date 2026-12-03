"""Camera-ray to global-direction rotation.

Coordinates: +X right, +Y forward, +Z up.
Ideal gimbal: pan right positive, tilt up positive.

Hardware mount calibration and lens distortion are not included.
"""
from math import (
    radians, degrees, sin, cos, atan2, hypot, sqrt
)

from fusion.camera_geometry import (
    CameraIntrinsics,
)


def camera_ray(x, y, camera: CameraIntrinsics):
    """Unnormalized camera-frame ray from an undistorted pixel."""
    dx = (x - camera.cx) / camera.fx
    dz = -(y - camera.cy) / camera.fy
    return dx, 1.0, dz


def rotate_ray(ray, pan_deg, tilt_deg):
    """Rotate camera ray by tilt, then global pan."""
    x, y, z = ray

    tilt = radians(tilt_deg)
    yt = cos(tilt) * y - sin(tilt) * z
    zt = sin(tilt) * y + cos(tilt) * z

    pan = radians(pan_deg)
    xg = cos(pan) * x + sin(pan) * yt
    yg = -sin(pan) * x + cos(pan) * yt

    norm = sqrt(xg*xg + yg*yg + zt*zt)
    return xg/norm, yg/norm, zt/norm


def global_angles(ray):
    x, y, z = ray
    az = degrees(atan2(x, y))
    el = degrees(atan2(z, hypot(x, y)))
    return az, el


def pixel_to_global(x, y, intrinsics, pan_deg, tilt_deg):
    ray = camera_ray(x, y, intrinsics)
    return global_angles(
        rotate_ray(ray, pan_deg, tilt_deg)
    )


if __name__ == "__main__":
    # Synthetic camera intrinsics, NOT actual camera calibration.
    cam = CameraIntrinsics(
        160, 120, 100.0, 100.0, 79.5, 59.5
    )

    def check(name, actual, expected, tolerance=1e-6):
        assert all(
            abs(a - e) < tolerance
            for a, e in zip(actual, expected)
        ), (name, actual, expected)
        print(f"{name:<32}: {tuple(round(v, 4) for v in actual)}")

    print("===== CHECKPOINT 9.3.3D: CAMERA ROTATION =====")

    check(
        "Camera center, zero pose",
        pixel_to_global(79.5, 59.5, cam, 0, 0),
        (0, 0),
    )
    check(
        "Camera center, pan right 30",
        pixel_to_global(79.5, 59.5, cam, 30, 0),
        (30, 0),
    )
    check(
        "Camera center, tilt up 15",
        pixel_to_global(79.5, 59.5, cam, 0, 15),
        (0, 15),
    )
    check(
        "Camera center, pan and tilt",
        pixel_to_global(79.5, 59.5, cam, -20, 12),
        (-20, 12),
    )
    check(
        "Right pixel, zero pose",
        pixel_to_global(119.5, 59.5, cam, 0, 0),
        (21.80140948635, 0),
    )
    check(
        "Right pixel, pan 30",
        pixel_to_global(119.5, 59.5, cam, 30, 0),
        (51.80140948635, 0),
    )
    check(
        "Above center, zero pose",
        pixel_to_global(79.5, 29.5, cam, 0, 0),
        (0, 16.69924423399),
    )

    print("\nPASS: All 7 camera orientation tests passed")
    print("NOTE: Ideal mounting and synthetic intrinsics only.")
