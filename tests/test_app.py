from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.server.app import RATE_LIMIT_REQUESTS, _request_timestamps, app, pipeline
from src.server.generate import GenerationError

FAKE_RESULT = {
    "answer": "PagedAttention stores key and value caches in separate blocks [1].",
    "sources": [
        {
            "id": 1,
            "source": "vllm",
            "relative_path": "docs/design/paged_attention.md",
            "heading": "Paged Attention",
            "text": "The key and value cache are stored in separate blocks.",
        }
    ],
    "timings_ms": {
        "embed_ms": 40.0,
        "search_ms": 4.5,
        "gen_ms": 1150.0,
        "sum_stages_ms": 1194.5,
    },
}


@pytest.fixture
def client():
    _request_timestamps.clear()
    with patch.object(pipeline, "load") as mock_load:
        pipeline.chunks = [{"text": "dummy"}] * 7190
        with TestClient(app) as c:
            yield c
        mock_load.assert_called_once()
    _request_timestamps.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks": 7190}


def test_ask_success(client):
    with patch.object(pipeline, "query", return_value=FAKE_RESULT) as mock_query:
        resp = client.post("/ask", json={"question": "How are KV caches stored?", "k": 3})

    assert resp.status_code == 200
    assert resp.json() == FAKE_RESULT
    mock_query.assert_called_once_with("How are KV caches stored?", k=3)


def test_ask_rejects_blank_question(client):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_ask_rejects_empty_question(client):
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_rejects_too_long_question(client):
    resp = client.post("/ask", json={"question": "a" * 501})
    assert resp.status_code == 422


def test_ask_rejects_invalid_k(client):
    assert client.post("/ask", json={"question": "test", "k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "test", "k": 11}).status_code == 422


def test_ask_maps_generation_error_to_502(client):
    with patch.object(
        pipeline,
        "query",
        side_effect=GenerationError("Upstream LLM request failed (HTTP 500)."),
    ):
        resp = client.post("/ask", json={"question": "How does PagedAttention work?"})

    assert resp.status_code == 502
    assert "Upstream LLM request failed" in resp.json()["detail"]


def test_ask_rate_limit(client):
    with patch.object(pipeline, "query", return_value=FAKE_RESULT):
        for _ in range(RATE_LIMIT_REQUESTS):
            assert client.post("/ask", json={"question": "test"}).status_code == 200

        blocked = client.post("/ask", json={"question": "test"})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers

    # /health stays unthrottled even when /ask is rate-limited
    assert client.get("/health").status_code == 200