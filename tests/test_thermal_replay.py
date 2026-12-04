from pathlib import Path

import pytest

from integration.thermal_replay import replay


@pytest.mark.parametrize(
    "session,expected_frames,expected_motion,expected_tracks",
    [
        (
            "20261119_135543_drone_retreating",
            261, 163, 27,
        ),
        (
            "20261119_135943_background_noise_only",
            263, 12, 4,
        ),
    ],
)
def test_thermal_replay(
    session, expected_frames, expected_motion, expected_tracks
):
    video = (
        Path("data/raw/Nov19_Multimodal")
        / session / "thermal.mkv"
    )

    events = list(replay(video))

    assert len(events) == expected_frames

    motion_count = sum(
        event["motion_detected"] for event in events
    )
    assert motion_count == expected_motion

    track_ids = {
        track["track_id"]
        for event in events
        for track in event["tracks"]
    }
    assert len(track_ids) == expected_tracks

    for event in events:
        obs = event["observation"]

        assert obs["confirmed"] is False
        assert obs["coordinate_frame"] == "thermal_pixel"
        assert obs["azimuth_deg"] is None

        if event["motion_detected"]:
            assert obs["detected"]
            assert obs["track_id"] >= 1
            assert 0 <= obs["center_x_px"] < 160
            assert 0 <= obs["center_y_px"] < 120

    print(
        f"\n{session}: "
        f"{motion_count}/{len(events)} motion frames, "
        f"{len(track_ids)} tracks"
    )
