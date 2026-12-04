"""Launcher configuration tests without opening windows."""

import sys

import pytest

from integration.demo_launcher import commands


def test_synthetic_mode():
    result = commands("synthetic", 8000)

    assert set(result) == {
        "gateway", "dashboard", "publisher"
    }
    assert result["gateway"][0] == sys.executable
    assert "integration.demo_rgb_stream" in result["publisher"]
    assert "http://127.0.0.1:8000" in result["publisher"]


def test_dashboard_only_mode():
    result = commands("dashboard", 18765)

    assert set(result) == {"gateway", "dashboard"}
    assert "18765" in result["gateway"]


@pytest.mark.parametrize(
    "mode,port",
    [
        ("invalid", 8000),
        ("synthetic", 0),
        ("synthetic", 65536),
    ],
)
def test_invalid_configuration(mode, port):
    with pytest.raises(ValueError):
        commands(mode, port)
