import io
import json
import urllib.error
from unittest.mock import MagicMock, patch
import pytest

from src.server.generate import GenerationError, generate_answer

SAMPLE_CHUNKS = [
    {
        "source": "vllm",
        "relative_path": "docs/design/paged_attention.md",
        "text": "PagedAttention divides the KV cache into fixed-size blocks (pages) that can be stored in non-contiguous physical GPU memory.",
    },
    {
        "source": "onnxruntime",
        "relative_path": "docs/execution-providers/CUDA-ExecutionProvider.md",
        "text": "Enable CUDA graph capture in ONNX Runtime by setting enable_cuda_graph to True in provider options to reduce kernel launch overhead.",
    },
]


def _mock_gemini_response(text: str, finish_reason: str = "STOP") -> MagicMock:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": text}]},
                "finishReason": finish_reason,
            }
        ]
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    return mock_resp


def test_cited_answer_from_chunks(monkeypatch):
    """Test 1: Question covered by the 2 chunks returns a cited answer and positive latency."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-valid-key")
    canned_reply = (
        "PagedAttention eliminates memory fragmentation by splitting the KV cache into fixed-size "
        "blocks stored in non-contiguous physical GPU memory [1]."
    )

    with patch("urllib.request.urlopen", return_value=_mock_gemini_response(canned_reply)) as mock_open:
        answer, elapsed = generate_answer(
            "How does PagedAttention store KV cache blocks?",
            SAMPLE_CHUNKS,
        )

    assert "[1]" in answer
    assert elapsed >= 0.0

    # Verify API key is sent in header, never in URL
    req_obj = mock_open.call_args[0][0]
    assert "key=" not in req_obj.full_url
    assert req_obj.get_header("X-goog-api-key") == "test-valid-key"


def test_unanswerable_question_returns_fallback(monkeypatch):
    """Test 2: Question outside the provided chunks returns the exact fallback sentence."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-valid-key")
    fallback = "The provided documentation does not contain enough information to answer this question."

    with patch("urllib.request.urlopen", return_value=_mock_gemini_response(fallback)):
        answer, _ = generate_answer(
            "What is the default batch size for PyTorch DataLoader?",
            SAMPLE_CHUNKS,
        )

    assert answer == fallback


def test_bad_api_key_raises_generation_error(monkeypatch):
    """Test 3: Invalid API key triggers HTTPError and raises sanitized GenerationError."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-INVALID-KEY")

    error_body = io.BytesIO(b'{"error": {"code": 400, "message": "API key not valid."}}')
    http_err = urllib.error.HTTPError(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent",
        code=400,
        msg="Bad Request",
        hdrs=None,  # type: ignore[arg-type]
        fp=error_body,
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(GenerationError) as exc_info:
            generate_answer("How does PagedAttention work?", SAMPLE_CHUNKS)

    assert "HTTP 400" in str(exc_info.value)
    # Ensure raw API error internals aren't leaked in the exception message
    assert "API key not valid" not in str(exc_info.value)