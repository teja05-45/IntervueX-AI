from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app


def test_health_payload_shape():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_frontend_index_served():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert b"AI Interview Agent" in response.content


def test_openapi_available():
    with TestClient(app) as client:
        response = client.get("/openapi.json")
        assert response.status_code == 200
        paths = response.json()["paths"]
        for expected in (
            "/health",
            "/resume/parse",
            "/resume/analyze",
            "/roles/extract",
            "/interview/start",
            "/interview/{session_id}/question",
            "/interview/{session_id}/answer",
            "/interview/{session_id}/answer/audio",
            "/interview/{session_id}/report",
            "/interview/{session_id}/export",
            "/interview/{session_id}",
        ):
            assert expected in paths
