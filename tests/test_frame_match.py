"""Frame identity and duplicate-annotation prevention."""

from visual.frame_match import select_overlay_data


def observation(frame_index=125, track_id=7):
    return {
        "frame_index": frame_index,
        "timestamp_sec": 100.0,
        "coordinate_frame": "basler_rgb_pixel_normalized",
        "class_name": "drone",
        "confidence": 0.9,
        "track_id": track_id,
        "bbox_x": 0.4,
        "bbox_y": 0.4,
        "bbox_width": 0.2,
        "bbox_height": 0.2,
    }


def select(**overrides):
    args = {
        "frame_index": 125,
        "frame_annotations": "raw",
        "observation": observation(),
        "histories": {
            "7": [
                {"center_x": 0.45, "center_y": 0.5}
            ]
        },
        "predictions": {
            "7": {
                "generated_at_sec": 100.01,
                "model_name": "synthetic_test_fixture",
                "points": [
                    {"center_x": 0.55, "center_y": 0.5}
                ],
            }
        },
    }
    args.update(overrides)
    return select_overlay_data(**args)


def test_matching_raw_frame():
    result = select()

    assert len(result["observations"]) == 1
    assert "7" in result["histories"]
    assert "7" in result["predictions"]


def test_mismatched_frame_rejected():
    result = select(frame_index=126)

    assert result["observations"] == []
    assert result["histories"] == {}
    assert result["predictions"] == {}


def test_annotated_frame_not_overlaid():
    result = select(frame_annotations="annotated")

    assert result["observations"] == []
    assert result["predictions"] == {}


def test_unknown_annotation_state_not_overlaid():
    result = select(frame_annotations="unknown")

    assert result["observations"] == []


def test_legacy_frame_without_index_not_overlaid():
    result = select(frame_index=None)

    assert result["observations"] == []


def test_untracked_detection_has_no_history():
    result = select(
        observation=observation(track_id=None)
    )

    assert len(result["observations"]) == 1
    assert result["histories"] == {}
    assert result["predictions"] == {}


def test_prediction_older_than_observation_rejected():
    result = select(
        predictions={
            "7": {
                "generated_at_sec": 99.0,
                "model_name": "synthetic_test_fixture",
                "points": [
                    {"center_x": 0.6, "center_y": 0.6}
                ],
            }
        }
    )

    assert len(result["observations"]) == 1
    assert "7" in result["histories"]
    assert result["predictions"] == {}


def test_wrong_coordinate_frame_rejected():
    obs = observation()
    obs["coordinate_frame"] = "thermal_pixel"

    result = select(observation=obs)

    assert result["observations"] == []


def test_other_tracks_not_overlaid():
    result = select(
        histories={"7": [], "8": []},
        predictions={
            "8": {
                "generated_at_sec": 100.01,
                "points": [],
            }
        },
    )

    assert set(result["histories"]) == {"7"}
    assert result["predictions"] == {}
