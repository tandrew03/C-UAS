import pytest

from integration.visual_adapter import normalize_detection


def sample(**overrides):
    args = {
        "timestamp_sec": 100.0,
        "frame_index": 15,
        "class_name": "drone",
        "confidence": 0.92,
        "track_id": 7,
        "xyxy": (480, 280, 800, 440),
        "frame_width": 1280,
        "frame_height": 720,
    }
    args.update(overrides)
    return normalize_detection(**args)


def test_normalized_bounding_box():
    result = sample()

    assert result.class_name == "drone"
    assert result.track_id == 7
    assert result.confidence == pytest.approx(0.92)
    assert result.center_x == pytest.approx(0.5)
    assert result.center_y == pytest.approx(0.5)
    assert result.bbox_width == pytest.approx(0.25)
    assert result.bbox_height == pytest.approx(160 / 720)


def test_missing_track_id_allowed():
    result = sample(track_id=None)

    assert result.track_id is None


def test_multiple_object_classes():
    for name in ("drone", "bird", "airplane", "helicopter"):
        assert sample(class_name=name).class_name == name


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": 1.5},
        {"confidence": float("nan")},
        {"xyxy": (800, 280, 480, 440)},
        {"xyxy": (-10, 280, 800, 440)},
        {"xyxy": (480, 280, 1400, 440)},
        {"frame_width": 0},
        {"track_id": -1},
        {"timestamp_sec": float("inf")},
    ],
)
def test_invalid_observation_rejected(changes):
    with pytest.raises(ValueError):
        sample(**changes)


def test_serializable_payload():
    payload = sample().as_payload()

    assert payload["coordinate_frame"] == (
        "basler_rgb_pixel_normalized"
    )
    assert payload["track_id"] == 7
    assert payload["center_x"] == pytest.approx(0.5)
