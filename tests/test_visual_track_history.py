"""Regression tests for RGB tracking history."""

import pytest

from integration.visual_track_history import VisualTrackHistory


def test_single_track_history():
    history = VisualTrackHistory()

    history.update(7, 10.0, 0.40, 0.50, 0.90)
    history.update(7, 10.1, 0.45, 0.52, 0.92)
    history.update(7, 10.2, 0.50, 0.54, 0.94)

    points = history.history(7)

    assert len(points) == 3
    assert points[-1].center_x == pytest.approx(0.50)
    assert points[-1].timestamp_sec == pytest.approx(10.2)


def test_multiple_tracks_isolated():
    history = VisualTrackHistory()

    history.update(1, 10.0, 0.1, 0.2, 0.8)
    history.update(2, 10.0, 0.7, 0.8, 0.9)

    assert len(history.history(1)) == 1
    assert len(history.history(2)) == 1
    assert history.history(1)[0].center_x == 0.1


def test_bounded_history():
    history = VisualTrackHistory(max_points=3)

    for i in range(10):
        history.update(
            5, float(i), 0.5, 0.5, 0.9
        )

    points = history.history(5)

    assert len(points) == 3
    assert points[0].timestamp_sec == 7.0
    assert points[-1].timestamp_sec == 9.0


def test_out_of_order_rejected():
    history = VisualTrackHistory()

    history.update(1, 10.0, 0.5, 0.5, 0.9)

    with pytest.raises(ValueError):
        history.update(1, 9.0, 0.6, 0.5, 0.9)

    with pytest.raises(ValueError):
        history.update(1, 10.0, 0.6, 0.5, 0.9)


@pytest.mark.parametrize(
    "track_id,timestamp,x,y,confidence",
    [
        (-1, 10.0, 0.5, 0.5, 0.9),
        (None, 10.0, 0.5, 0.5, 0.9),
        (True, 10.0, 0.5, 0.5, 0.9),
        (1, float("nan"), 0.5, 0.5, 0.9),
        (1, 10.0, -0.1, 0.5, 0.9),
        (1, 10.0, 0.5, 1.2, 0.9),
        (1, 10.0, 0.5, 0.5, 1.5),
    ],
)
def test_invalid_observations_rejected(
    track_id, timestamp, x, y, confidence
):
    history = VisualTrackHistory()

    with pytest.raises(ValueError):
        history.update(
            track_id, timestamp, x, y, confidence
        )


def test_stale_tracks_pruned():
    history = VisualTrackHistory(stale_after_sec=3.0)

    history.update(1, 10.0, 0.2, 0.3, 0.9)
    history.update(2, 13.0, 0.7, 0.8, 0.8)

    active = history.active_tracks(14.0)

    assert set(active) == {2}

    removed = history.prune(14.0)

    assert removed == {1}
    assert history.history(1) == []
    assert len(history.history(2)) == 1


def test_missing_track_history():
    history = VisualTrackHistory()
    assert history.history(999) == []
