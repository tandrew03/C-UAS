"""Shared fixtures for isolated gateway integration tests."""

import pytest

from integration import live_gateway as gateway


@pytest.fixture(autouse=True)
def reset_gateway_state():
    """Prevent sensor observations leaking between tests."""

    def reset():
        with gateway._lock:
            gateway._latest["acoustic"] = None
            gateway._latest["thermal"] = None
            gateway._latest_thermal_metadata = None
            gateway._latest_visual = None
            gateway._visual_history._tracks.clear()
            gateway._latest_predictions.clear()
            gateway._latest_frame = None
            gateway._latest_frame_at = None

    reset()
    yield
    reset()
