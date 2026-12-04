"""Frame-matched RGB visualization for the existing dashboard."""

from visual.frame_match import select_overlay_data
from visual.rgb_overlay import render_rgb_overlay


def compose_rgb_frame(frame, frame_metadata, summary):
    """Render only overlays belonging to this raw RGB frame."""
    metadata = frame_metadata or {}
    data = summary if isinstance(summary, dict) else {}

    selected = select_overlay_data(
        frame_index=metadata.get("frame_index"),
        frame_annotations=metadata.get(
            "annotations", "unknown"
        ),
        observation=data.get("latest_visual_observation"),
        histories=data.get("visual_track_histories") or {},
        predictions=data.get(
            "visual_trajectory_predictions"
        ) or {},
    )

    return render_rgb_overlay(frame, **selected)


def parse_frame_headers(headers):
    """Extract the optional camera metadata safely."""
    raw_index = headers.get("x-frame-index")
    index = None

    if raw_index is not None and raw_index.isascii():
        if raw_index.isdecimal():
            index = int(raw_index)

    annotations = headers.get(
        "x-frame-annotations", "unknown"
    ).strip().lower()

    if annotations not in ("raw", "annotated", "unknown"):
        annotations = "unknown"

    return {
        "frame_index": index,
        "annotations": annotations,
    }
