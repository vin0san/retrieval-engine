import os
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

from src.server.generate import DEFAULT_GEMINI_MODEL


URL = "http://localhost:8000/ask"
OUT_PATH = Path("data/processed/profile_results.json")
ROUNDS = 3  # round 0 = warm-up, not counted

MODEL_NAME = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
SLEEP_SEC = 4.5  # bump to 2.0 if the API rate-limits you

QUESTIONS = [
    # vLLM
    "How does vLLM's multi-head query attention kernel handle paged KV caches?",
    "What does MRV2 use to avoid memory spikes on long prompts?",
    "How does continuous batching improve throughput in vLLM?",
    "How does CUDA graph capture memory usage compare between vLLM V1 and V0?",
    # ONNX Runtime
    "How do you reduce CUDA kernel launch overhead in ONNX Runtime?",
    "How does dynamic quantization work in ONNX Runtime?",
    "What execution providers are available for GPU inference in ONNX Runtime?",
    # PyTorch
    "What is the difference between torch.compile and eager mode?",
    "How does FlashAttention or scaled_dot_product_attention work in PyTorch?",
    # Out-of-domain
    "How do I configure Redis AOF persistence?",
]

STAGES = ("embed_ms", "search_ms", "gen_ms", "sum_stages_ms")


def ask(q: str) -> dict | None:
    req = urllib.request.Request(
        URL,
        data=json.dumps({"question": q}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        out = json.load(urllib.request.urlopen(req, timeout=60))
        return out["timings_ms"]
    except Exception as e:
        print(f"  FAILED: {q} -> {e}")
        return None


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    s = sorted(values)
    rank = math.ceil(0.95 * len(s)) - 1
    return s[max(0, min(rank, len(s) - 1))]


def summarize(samples: dict[str, list[float]]) -> dict:
    summary = {}
    for stage, vals in samples.items():
        if not vals:
            continue
        summary[stage] = {
            "median_ms": round(statistics.median(vals), 2),
            "p95_ms": round(p95(vals), 2),
            "min_ms": round(min(vals), 2),
            "max_ms": round(max(vals), 2),
        }
    return summary


def main() -> None:
    samples: dict[str, list[float]] = {stage: [] for stage in STAGES}
    failed = 0

    for r in range(ROUNDS):
        label = "warm-up (not counted)" if r == 0 else f"measured {r}/{ROUNDS - 1}"
        print(f"\n=== Round {r}: {label} ===")
        for q in QUESTIONS:
            timings = ask(q)
            if timings is None:
                if r > 0:
                    failed += 1
                continue
            if r > 0:
                for stage in STAGES:
                    samples[stage].append(timings[stage])
                print(
                    f"  [embed: {timings['embed_ms']}ms | "
                    f"search: {timings['search_ms']}ms | "
                    f"gen: {timings['gen_ms']}ms]"
                )
            else:
                print(f"  warm-up ok: {q[:50]}...")

            if SLEEP_SEC > 0:
                time.sleep(SLEEP_SEC)

    n_samples = len(samples["sum_stages_ms"])
    summary = summarize(samples)

    gen_share_pct = 0.0
    if n_samples > 0 and summary["sum_stages_ms"]["median_ms"] > 0:
        gen_share_pct = round(
            (sum(samples["gen_ms"]) / sum(samples["sum_stages_ms"])) * 100.0, 2
        )

    result = {
        "model": MODEL_NAME,
        "rounds_measured": ROUNDS - 1,
        "sample_count": n_samples,
        "failed_count": failed,
        "gen_share_of_total_pct": gen_share_pct,
        "summary": summary,
        "raw_samples": samples,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved {n_samples} measured samples ({failed} failed) to {OUT_PATH}")
    print(f"Model: {MODEL_NAME}")
    for stage, stats in summary.items():
        print(f"  {stage:14s} median={stats['median_ms']}ms  p95={stats['p95_ms']}ms")
    print(f"  gen share of total: {gen_share_pct}%")


if __name__ == "__main__":
    main()