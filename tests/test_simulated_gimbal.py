import pytest

from integration.simulated_gimbal import SimulatedGimbal


def test_initial_state():
    gimbal = SimulatedGimbal()
    state = gimbal.state()

    assert state.pan_deg == 0
    assert state.tilt_deg == 0
    assert state.mode == "IDLE"


def test_calibrated_synthetic_cue():
    gimbal = SimulatedGimbal()

    assert gimbal.cue(
        25.0, 10.0,
        calibrated=True,
        authorized=True,
    )

    assert gimbal.state().pan_deg == 25.0
    assert gimbal.state().tilt_deg == 10.0
    assert gimbal.state().mode == "SIMULATED_CUE"


def test_uncalibrated_cue_rejected():
    gimbal = SimulatedGimbal()

    assert not gimbal.cue(
        25.0, 10.0,
        calibrated=False,
        authorized=True,
    )

    assert gimbal.state().pan_deg == 0
    assert gimbal.state().mode == "INHIBITED"


def test_unauthorized_cue_rejected():
    gimbal = SimulatedGimbal()

    assert not gimbal.cue(
        25.0, 10.0,
        calibrated=True,
        authorized=False,
    )

    assert gimbal.state().pan_deg == 0


@pytest.mark.parametrize(
    "pan,tilt",
    [
        (120.0, 0.0),
        (0.0, 80.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
    ],
)
def test_invalid_cues_rejected(pan, tilt):
    gimbal = SimulatedGimbal()

    assert not gimbal.cue(
        pan, tilt,
        calibrated=True,
        authorized=True,
    )

    assert gimbal.state().pan_deg == 0
    assert gimbal.state().tilt_deg == 0


def test_hold():
    gimbal = SimulatedGimbal()

    gimbal.cue(
        15.0, 5.0,
        calibrated=True,
        authorized=True,
    )

    state = gimbal.hold()

    assert state.mode == "HOLD"
    assert state.pan_deg == 15.0
    assert state.tilt_deg == 5.0
