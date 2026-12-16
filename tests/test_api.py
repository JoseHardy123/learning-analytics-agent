"""HTTP/WebSocket surface tests (no models loaded)."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from learning_agent.api.server import create_app


@pytest.fixture
def client(config):
    app = create_app(config)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 51000)) as test_client:
        yield test_client


def test_live_page_served(client):
    response = client.get("/live")
    assert response.status_code == 200
    assert "实时识别" in response.text


def test_dashboard_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "学习状态分析 Agent" in response.text


def test_unknown_job_returns_404(client):
    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_upload_rejects_non_video(client):
    files = {"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    response = client.post("/api/jobs", files=files)
    assert response.status_code == 415


def test_upload_rejects_empty_file(client):
    files = {"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")}
    response = client.post("/api/jobs", files=files)
    assert response.status_code == 400


def test_websocket_requires_start_before_frames(client):
    """A frame before ``start`` is ignored instead of crashing the stream."""
    with client.websocket_connect("ws://127.0.0.1/ws/live") as websocket:
        websocket.send_bytes(b"not-a-frame")
        websocket.send_json({"type": "ping"})
        assert websocket.receive_json() == {"type": "pong"}


def test_live_recent_starts_empty(client):
    response = client.get("/api/live/recent")
    assert response.status_code == 200
    assert response.json() == {"analyses": []}
