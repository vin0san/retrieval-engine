from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.server.app import app, pipeline
from src.server.generate import GenerationError


@pytest.fixture
def client():
    with patch.object(pipeline, "load") as mock_load:
        pipeline.chunks = [{"text": "dummy"}] * 7190
        with TestClient(app) as c:
            yield c
        mock_load.assert_called_once()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks": 7190}


def test_ask_success(client):
    fake_result = {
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
            "embed_ms": 75.0,
            "search_ms": 5.0,
            "gen_ms": 1200.0,
            "sum_stages_ms": 1280.0,
        },
    }
    with patch.object(pipeline, "query", return_value=fake_result) as mock_query:
        resp = client.post("/ask", json={"question": "How are KV caches stored?", "k": 3})

    assert resp.status_code == 200
    assert resp.json() == fake_result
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