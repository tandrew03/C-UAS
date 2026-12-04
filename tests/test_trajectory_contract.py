"""Trajectory exchange contract tests with synthetic predictions."""

import pytest

from integration.trajectory_contract import (
    PredictedPoint,
    TrajectoryPrediction,
)


def example_prediction():
    return TrajectoryPrediction(
        track_id=7,
        generated_at_sec=100.0,
        model_name="synthetic_test_fixture",
        points=(
            PredictedPoint(100.1, 0.51, 0.50),
            PredictedPoint(100.2, 0.53, 0.51),
            PredictedPoint(100.3, 0.55, 0.52),
        ),
    )


def test_valid_trajectory():
    prediction = example_prediction()
    payload = prediction.as_payload()

    assert payload["track_id"] == 7
    assert len(payload["points"]) == 3
    assert payload["points"][0]["center_x"] == 0.51
    assert payload["model_name"] == "synthetic_test_fixture"


def test_optional_uncertainty():
    point = PredictedPoint(
        100.1, 0.5, 0.5, uncertainty_radius=0.02
    )

    assert point.uncertainty_radius == 0.02


@pytest.mark.parametrize(
    "points",
    [
        (),
        (PredictedPoint(100.0, 0.5, 0.5),),
        (
            PredictedPoint(100.2, 0.5, 0.5),
            PredictedPoint(100.1, 0.6, 0.5),
        ),
    ],
)
def test_invalid_prediction_times(points):
    with pytest.raises(ValueError):
        TrajectoryPrediction(
            track_id=1,
            generated_at_sec=100.0,
            model_name="synthetic_test_fixture",
            points=points,
        )


@pytest.mark.parametrize(
    "x,y",
    [
        (-0.1, 0.5),
        (1.1, 0.5),
        (0.5, float("nan")),
        (float("inf"), 0.5),
    ],
)
def test_invalid_predicted_positions(x, y):
    with pytest.raises(ValueError):
        PredictedPoint(100.1, x, y)


def test_unidentified_predictor_rejected():
    with pytest.raises(ValueError):
        TrajectoryPrediction(
            track_id=1,
            generated_at_sec=100.0,
            model_name="",
            points=(PredictedPoint(100.1, 0.5, 0.5),),
        )


def test_invalid_uncertainty_rejected():
    with pytest.raises(ValueError):
        PredictedPoint(
            100.1, 0.5, 0.5, uncertainty_radius=-0.1
        )


def test_unsupported_frame_rejected():
    with pytest.raises(ValueError):
        TrajectoryPrediction(
            track_id=1,
            generated_at_sec=100.0,
            model_name="synthetic_test_fixture",
            points=(PredictedPoint(100.1, 0.5, 0.5),),
            coordinate_frame="gimbal_centered",
        )
