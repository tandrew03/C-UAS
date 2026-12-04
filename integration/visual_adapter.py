"""Normalize YOLO/ByteTrack detections for the local C-UAS system.

No model loading, camera acquisition, or physical gimbal commands.
Coordinates are normalized against the original RGB frame.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class VisualObservation:
    timestamp_sec: float
    frame_index: int
    class_name: str
    confidence: float
    track_id: int | None
    bbox_x: float
    bbox_y: float
    bbox_width: float
    bbox_height: float
    center_x: float
    center_y: float
    frame_width: int
    frame_height: int
    coordinate_frame: str = "basler_rgb_pixel_normalized"

    def as_payload(self):
        return asdict(self)


def normalize_detection(
    *,
    timestamp_sec,
    frame_index,
    class_name,
    confidence,
    track_id,
    xyxy,
    frame_width,
    frame_height,
):
    """Convert YOLO xyxy pixel coordinates to normalized coordinates."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Invalid frame dimensions")

    if frame_index < 0:
        raise ValueError("Invalid frame index")

    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("Invalid object class")

    if not math.isfinite(timestamp_sec) or timestamp_sec < 0:
        raise ValueError("Invalid timestamp")

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")

    if track_id is not None and (
        not isinstance(track_id, int)
        or isinstance(track_id, bool)
        or track_id < 0
    ):
        raise ValueError("Invalid track ID")

    if len(xyxy) != 4:
        raise ValueError("Bounding box requires four coordinates")

    x1, y1, x2, y2 = map(float, xyxy)

    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("Nonfinite bounding box")

    if not (0 <= x1 < x2 <= frame_width):
        raise ValueError("Invalid horizontal bounding box")

    if not (0 <= y1 < y2 <= frame_height):
        raise ValueError("Invalid vertical bounding box")

    return VisualObservation(
        timestamp_sec=float(timestamp_sec),
        frame_index=int(frame_index),
        class_name=class_name.strip().lower(),
        confidence=float(confidence),
        track_id=track_id,
        bbox_x=x1 / frame_width,
        bbox_y=y1 / frame_height,
        bbox_width=(x2 - x1) / frame_width,
        bbox_height=(y2 - y1) / frame_height,
        center_x=(x1 + x2) / (2 * frame_width),
        center_y=(y1 + y2) / (2 * frame_height),
        frame_width=frame_width,
        frame_height=frame_height,
    )
