"""Pinhole camera geometry for thermal target observations.

No camera calibration is assumed. Intrinsic parameters must be
supplied from measurements or verified documentation.
"""

from dataclasses import dataclass
from math import atan2, degrees, radians, tan


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid image dimensions")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Focal lengths must be positive")

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        vfov_deg: float,
    ):
        if not 0 < hfov_deg < 180:
            raise ValueError("Invalid horizontal FOV")
        if not 0 < vfov_deg < 180:
            raise ValueError("Invalid vertical FOV")

        fx = (width / 2) / tan(radians(hfov_deg / 2))
        fy = (height / 2) / tan(radians(vfov_deg / 2))

        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=(width - 1) / 2,
            cy=(height - 1) / 2,
        )


def pixel_to_angles(x, y, camera: CameraIntrinsics):
    """Return azimuth/elevation relative to camera optical axis.

    Assumes an undistorted pinhole image with x right, y down.
    Positive output azimuth is right, elevation is up.
    """

    if not (0 <= x < camera.width):
        raise ValueError("Pixel x outside image")
    if not (0 <= y < camera.height):
        raise ValueError("Pixel y outside image")

    dx = (x - camera.cx) / camera.fx
    dz = -(y - camera.cy) / camera.fy

    azimuth_deg = degrees(atan2(dx, 1.0))
    elevation_deg = degrees(
        atan2(dz, (1.0 + dx * dx) ** 0.5)
    )

    return azimuth_deg, elevation_deg


if __name__ == "__main__":
    # Synthetic intrinsics exclusively for unit testing.
    camera = CameraIntrinsics(
        width=160,
        height=120,
        fx=100.0,
        fy=100.0,
        cx=79.5,
        cy=59.5,
    )

    center = pixel_to_angles(79.5, 59.5, camera)
    right = pixel_to_angles(119.5, 59.5, camera)
    up = pixel_to_angles(79.5, 29.5, camera)

    assert abs(center[0]) < 1e-9
    assert abs(center[1]) < 1e-9
    assert right[0] > 0
    assert up[1] > 0

    print("===== CHECKPOINT 9.3.3B: CAMERA GEOMETRY =====")
    print("Synthetic camera only, NOT real calibration")
    print("Image center:", center)
    print("Right of center:", right)
    print("Above center:", up)
    print("PASS: Camera projection geometry tests passed")
