"""Select visual overlays only for the correct raw RGB frame.

Unknown or already annotated frames are never overlaid.
A frame index must match the visual observation exactly.
"""

def select_overlay_data(
    *,
    frame_index,
    frame_annotations,
    observation,
    histories=None,
    predictions=None,
):
    empty = {
        "observations": [],
        "histories": {},
        "predictions": {},
    }

    # Never overlay already annotated or unknown JPEG content.
    if frame_annotations != "raw":
        return empty

    if (
        frame_index is None
        or isinstance(frame_index, bool)
        or not isinstance(frame_index, int)
        or frame_index < 0
        or not isinstance(observation, dict)
    ):
        return empty

    if observation.get("frame_index") != frame_index:
        return empty

    if observation.get("coordinate_frame") != (
        "basler_rgb_pixel_normalized"
    ):
        return empty

    track_id = observation.get("track_id")
    key = str(track_id) if track_id is not None else None

    matched_histories = {}
    matched_predictions = {}

    if key is not None:
        if key in (histories or {}):
            matched_histories[key] = histories[key]

        if key in (predictions or {}):
            candidate = predictions[key]
            observed_at = observation.get("timestamp_sec")
            generated_at = candidate.get("generated_at_sec")

            # Never show a prediction generated before this observation
            # or a prediction whose timestamp has no valid relationship
            # to the observed frame.
            if (
                isinstance(observed_at, (int, float))
                and isinstance(generated_at, (int, float))
                and not isinstance(observed_at, bool)
                and not isinstance(generated_at, bool)
                and observed_at <= generated_at
            ):
                matched_predictions[key] = candidate

    return {
        "observations": [observation],
        "histories": matched_histories,
        "predictions": matched_predictions,
    }
