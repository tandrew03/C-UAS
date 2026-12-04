"""Combined sensor interoperability regression."""

from integration.combined_replay import run_independent_replay


def test_combined_replay():
    result = run_independent_replay()

    assert result["acoustic_windows"] == 6
    assert result["acoustic_confirmed"] == 4
    assert result["thermal_frames"] == 30
    assert result["thermal_motion_frames"] == 13
    assert result["fusion_state"] == "ACOUSTIC_ONLY"
    assert result["same_target_verified"] is False
    assert result["ptz_command_authorized"] is False
    assert result["synchronized"] is False
    assert result["thermal_track_id"] >= 1
