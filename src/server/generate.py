import json
import logging
import os
import socket
import time
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


class GenerationError(Exception):
    """Raised when LLM generation fails, times out, or is blocked."""


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Format retrieved chunks with source attribution and strict grounding instructions."""
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        source = f"{chunk.get('source', 'unknown')}/{chunk.get('relative_path', '')}"
        text = chunk.get("text", "").strip()
        context_blocks.append(f"[{idx}] (Source: {source})\n{text}")

    context_str = "\n\n---\n\n".join(context_blocks)

    return (
        "You are a technical documentation assistant. Answer the user's question using ONLY "
        "the provided context excerpts below.\n"
        "- Cite your sources inline using bracketed numbers like [1] or [2].\n"
        "- Do not rely on outside knowledge or extrapolate beyond what is explicitly stated.\n"
        "- If the provided context does not contain enough information to answer the question, "
        'reply exactly with: "The provided documentation does not contain enough information to answer this question."\n\n'
        f"### Context\n{context_str}\n\n"
        f"### Question\n{query}\n\n"
        "### Answer"
    )


def _call_llm(prompt: str, timeout: float = 30.0) -> str:
    """Isolated provider call (Google AI Studio / Gemini REST API).
    Swap this function body to change providers without touching the rest of the pipeline.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY is missing from environment.")
        raise GenerationError("LLM provider configuration error.")

    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        logger.error("Gemini API HTTP %s (%s): %s", e.code, e.reason, detail)
        raise GenerationError(f"Upstream LLM request failed (HTTP {e.code}).") from e
    except (urllib.error.URLError, TimeoutError, socket.timeout) as e:
        logger.error("Gemini API network/timeout error: %s", e)
        raise GenerationError("Upstream LLM request timed out or failed to connect.") from e
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON returned by Gemini API: %s", e)
        raise GenerationError("Invalid response received from upstream LLM.") from e

    # Check prompt-level block before inspecting candidates
    prompt_feedback = body.get("promptFeedback", {})
    if block_reason := prompt_feedback.get("blockReason"):
        logger.warning("Gemini prompt blocked (blockReason=%s)", block_reason)
        raise GenerationError(f"Request was blocked by content policy ({block_reason}).")

    candidates = body.get("candidates")
    if not candidates:
        logger.error("Gemini returned no candidates: %s", body)
        raise GenerationError("Upstream LLM returned an empty response.")

    candidate = candidates[0]
    finish_reason = candidate.get("finishReason", "UNKNOWN")

    if finish_reason not in ("STOP", "MAX_TOKENS"):
        logger.warning("Gemini generation terminated abnormally (finishReason=%s)", finish_reason)
        raise GenerationError(f"Response generation stopped early ({finish_reason}).")

    parts = candidate.get("content", {}).get("parts", [])
    text_chunks = [part["text"] for part in parts if "text" in part]
    if not text_chunks:
        logger.error("Gemini candidate contained no text parts (finishReason=%s)", finish_reason)
        raise GenerationError("Upstream LLM returned no text content.")

    answer = "".join(text_chunks).strip()
    if finish_reason == "MAX_TOKENS":
        logger.warning("Gemini response was truncated due to MAX_TOKENS.")
        answer += "\n\n[Note: Response truncated due to output token limit.]"

    return answer


def generate_answer(query: str, chunks: list[dict]) -> tuple[str, float]:
    """Build prompt, time only the LLM network call, and raise GenerationError on failure."""
    if not chunks:
        return "No relevant context chunks were retrieved.", 0.0

    prompt = build_prompt(query, chunks)

    start = time.perf_counter()
    answer = _call_llm(prompt)
    elapsed = time.perf_counter() - start

    return answer, elapsed