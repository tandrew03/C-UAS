"""Webcam launcher integration without physical hardware."""

import sys

import pytest

from integration.demo_launcher import commands


def test_webcam_mode():
    specs = commands("webcam", 8000, camera=0)

    assert set(specs) == {
        "gateway", "dashboard", "publisher"
    }
    assert specs["publisher"][0] == sys.executable
    assert "visual.webcam_preview" in specs["publisher"]
    assert "--camera" in specs["publisher"]
    assert "0" in specs["publisher"]


def test_alternate_camera():
    specs = commands("webcam", 18765, camera=2)

    assert specs["publisher"][-4:] == [
        "--camera",
        "2",
        "--gateway",
        "http://127.0.0.1:18765",
    ]


def test_existing_modes_preserved():
    assert "integration.demo_rgb_stream" in (
        commands("synthetic", 8000)["publisher"]
    )
    assert "publisher" not in commands(
        "dashboard", 8000
    )


@pytest.mark.parametrize("camera", [-1, True, 1.5])
def test_invalid_camera_index(camera):
    with pytest.raises(ValueError):
        commands("webcam", 8000, camera=camera)
