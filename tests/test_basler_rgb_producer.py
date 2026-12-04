"""Basler producer contract tests without physical hardware."""

from types import SimpleNamespace

from visual.basler_rgb_live import (
    GatewayHTTPClient,
    extract_best_detection,
)


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        value = self.values[index]
        if isinstance(value, list):
            return FakeTensor(value)
        return FakeScalar(value)

    def tolist(self):
        return list(self.values)


class FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def fake_box(class_id, confidence, track_id, xyxy):
    return SimpleNamespace(
        conf=FakeTensor([confidence]),
        cls=FakeTensor([class_id]),
        id=(
            FakeTensor([track_id])
            if track_id is not None else None
        ),
        xyxy=FakeTensor([list(xyxy)]),
    )


def test_highest_confidence_detection_selected():
    result = SimpleNamespace(
        boxes=[
            fake_box(0, 0.60, 3, (10, 20, 30, 40)),
            fake_box(2, 0.93, 7, (50, 60, 90, 100)),
        ]
    )

    best = extract_best_detection(
        result,
        {0: "bird", 2: "drone"},
    )

    assert best["class_name"] == "drone"
    assert best["confidence"] == 0.93
    assert best["track_id"] == 7
    assert best["xyxy"] == (50, 60, 90, 100)


def test_empty_detection():
    result = SimpleNamespace(boxes=[])

    assert extract_best_detection(result, {}) is None


def test_detection_without_track_id():
    result = SimpleNamespace(
        boxes=[
            fake_box(
                2, 0.88, None,
                (10, 20, 30, 40),
            )
        ]
    )

    best = extract_best_detection(
        result, {2: "drone"}
    )

    assert best["track_id"] is None


def test_http_client_uses_gateway_base_url():
    class FakeSession:
        def post(self, url, **kwargs):
            self.url = url
            self.kwargs = kwargs
            return SimpleNamespace(status_code=200)

    session = FakeSession()

    client = GatewayHTTPClient(
        session, "http://127.0.0.1:8000/"
    )

    response = client.post(
        "/api/v1/camera/frame",
        content=b"jpeg",
        headers={"Content-Type": "image/jpeg"},
    )

    assert response.status_code == 200
    assert session.url == (
        "http://127.0.0.1:8000/api/v1/camera/frame"
    )
    assert session.kwargs["data"] == b"jpeg"
    assert session.kwargs["timeout"] == 2


def test_json_observation_transport():
    class FakeSession:
        def post(self, url, **kwargs):
            self.url = url
            self.kwargs = kwargs
            return SimpleNamespace(status_code=200)

    session = FakeSession()
    client = GatewayHTTPClient(
        session, "http://127.0.0.1:8000"
    )

    client.post(
        "/api/v1/visual-observations",
        json={"track_id": 7},
    )

    assert session.kwargs["json"] == {
        "track_id": 7
    }
    assert session.url.endswith(
        "/api/v1/visual-observations"
    )
