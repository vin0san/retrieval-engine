# retrieval-engine

Ask questions about the vLLM and ONNX Runtime documentation and get answers with citations.
Built to demonstrate inference-serving and ANN systems engineering, not framework-wrapper fluency.

**Live demo:** [TODO: Space link]

## What it does

1. You ask a question.
2. The question is embedded and matched against ~7K documentation chunks using a from-scratch HNSW index.
3. An LLM answers using only the retrieved chunks, with `[n]` citations, or says the docs don't cover it.

Example (real output, shortened):

```bash
curl -s -X POST localhost:7860/ask -H "Content-Type: application/json" \
  -d '{"question": "How does dynamic quantization work in ONNX Runtime?"}'
```

> Dynamic quantization calculates the quantization parameters (scale and zero point) for activations on-the-fly (online) and they are specific for each forward pass [2, 3]. These calculations increase the cost of inference, but usually achieve higher accuracy compared to static quantization [3].

The response also lists the source chunks and per-stage timings (embed / search / generation).

## Why This Project

Most RAG portfolio projects wire together a framework and a vector database.
That shows familiarity with the tools, not with how retrieval works underneath.

This project builds the retrieval core itself:

- a from-scratch HNSW index (Malkov & Yashunin) used as the real retrieval index
- an ONNX-quantized embedding pipeline
- per-stage latency profiling

It follows the same PyTorch → ONNX → validated → quantized workflow as my
skin-lesion-onnx-api project.

## What's Raw vs. What's a Library

Deliberate, not default.
Solved infrastructure (serialization, HTTP framework, LLM API calls) is used as-is.
The parts that demonstrate the skill (chunking, HNSW, batched inference, profiling) are hand-built.

| Layer | Raw | Library |
|---|---|---|
| Ingestion | Markdown loading, chunking | JSON / NumPy storage |
| Embedding | Batched inference | ONNX export, quantization (`optimum`, `onnxruntime`) |
| Retrieval core | HNSW, brute-force ground truth, profiling | FAISS (v2 baseline comparison only) |
| Generation | Grounded prompt, error handling | Gemini REST API (deliberately thin) |
| Serving | Pipeline, rate limit | FastAPI, Docker |

## Corpus

Derived from the `vLLM (Apache-2.0)` and `ONNX Runtime (MIT)` documentation (plain Markdown, chosen to avoid PDF/AST-parsing detours that don't serve the core goal).

- 393 documents (216 vLLM, 177 ONNX Runtime)

- 7,190 chunks after removing 4 exact duplicates

- Chunk size: 15–253 tokens, average ~145

A corpus this size is enough for a working demo, but too small for a meaningful latency comparison. Brute-force search over ~7K vectors already takes a few milliseconds. The large-scale HNSW vs. FAISS benchmark in v2 will use a public ANN dataset instead.

The processed chunks and embeddings are hosted in the HF dataset
`vin0san/retrieval-engine-data`. The quantized model is in `vin0san/bge-small-onnx-quantized`.

## Architecture

```text
Build time:
  Markdown docs → Loader → Chunker → chunks.json
  chunks.json → batched INT8 ONNX embedding → embeddings.npy
  embeddings.npy → HNSW index → hnsw_index.pkl (graph only)

Per request:
  question → embed (INT8 ONNX) → HNSW search (top-k) → grounded prompt → LLM
           → answer + sources + timings
```

## Results

**Ingestion**
- Frontmatter removal and code-fence-aware paragraph splitting
- Token-aware chunking with the `bge-small-en-v1.5` tokenizer
- Hard 256-token budget, verified on every chunk

**Embedding pipeline**
- ONNX export matches PyTorch: max absolute difference ~1.3e-7
- INT8 dynamic quantization: 133 MB → 33.8 MB (~3.9x smaller)
- FP32 vs. INT8 cosine similarity: 0.988–0.994 (5 sample texts)
- Not measured yet: FP32 vs. INT8 embedding latency
- Corpus embeddings were generated on a different CPU than my dev machine.
  Re-embedding the same text locally gives cosine ≈ 0.995–0.998 (INT8 dynamic-quantization noise),
  so near-tie rankings can reorder across machines.
  Self-retrieval on 200 sampled chunks: top-1 96%, top-5 98.5%.
  This is the easy case and measures ranking stability, not retrieval quality.

**HNSW (from scratch, simple neighbor selection, M=16, ef_construction=200)**

| Metric | Result |
|---|---|
| Recall@10 vs. brute force (ef_search=50) | 99.33% |
| Queries | 30 (5 hand-written, 25 sampled from the corpus) |
| Index build time | 31.8 s (~226 inserts/sec, pure Python) |
| Avg search time | HNSW 3.4 ms, brute force 4.4 ms |
| Pipeline load with saved index | 0.7 s |

- 25 of the 30 queries are chunk texts from the corpus itself, so they are easier than real user questions.
- At ~7K vectors, HNSW and vectorized brute force are comparable in speed. A real speed comparison needs far more vectors (v2).
- On a synthetic 3,000-vector test, recall@1 rose from 0.80 at ef_search=1 to 1.00 at ef_search≥25.
- The saved index stores only the graph. Loading is rejected if `M`, `ef_construction`,
  the vector count, or an embedding fingerprint doesn't match.

**End-to-end latency** (`results/profile_results.json`)

| Stage | Median | p95 | Share |
|---|---|---|---|
| Embed | 39.5 ms | 73.8 ms | ~3% |
| HNSW search | 4.4 ms | 10.8 ms | <0.5% |
| Generation | 1,174 ms | 1,661 ms | ~96% |
| Total | 1,225 ms | 1,728 ms | |

- Generation model: `gemini-3.5-flash-lite`.
- 20 samples: 10 questions × 2 rounds, after a warm-up round. One client, sequential, idle server.
- With 20 samples, p95 is the second-largest value.
- The question set includes refusals and out-of-corpus questions, which get shorter answers.
- **Takeaway:** HNSW search is ~4 ms of a ~1.2 s request. At this scale generation dominates,
  so making search faster would not change what a user feels. The index matters at larger N (v2).
- The first request after a server start is slower (~11.7 s vs. ~4.7 s warm on the same question; ~1.2 s median across the 20-sample profile run). Cause not yet isolated (local embed/search stay at ~25–32 ms / ~4 ms on both calls, so the delay is inside the upstream generation call).
**Container**
- Docker image: 1.97 GB on disk (442 MB content size), CPU-only PyTorch build.
- Model, data and index are downloaded and built at image build time.
  Verified: the pipeline loads with networking disabled.
- API: `POST /ask` (question, k), `GET /health`.
  Global in-memory sliding-window rate limit on `/ask` (10 req / 60 s, thread-safe, `/health` unthrottled).

## Known Limitations

- **Some questions are refused.** Of 10 trial questions, 4 got the "not enough information" answer.
  Two were correct refusals (outside the corpus).
  Of the other two, one looks like a docs gap (the docs only link to an explanation),
  and the other I didn't investigate. A query/doc vocabulary mismatch is one possible cause.
  Hybrid retrieval would target that. It's deferred.
- **Corpus scope:** only vLLM and ONNX Runtime docs.
- **Cross-machine embedding noise** (see above).
- **PyTorch is still imported in serving** for one mean-pooling function.
  A numpy version would drop it from the image.
- **Pure-Python HNSW:** no speed advantage over vectorized brute force at this scale.
- **Shared API key:** the demo is rate-limited and may run out of quota.

## Roadmap

### v1

- [x] Markdown ingestion + chunking
- [x] ONNX export validated against PyTorch, INT8 quantization, batched embedding
- [x] Brute-force ground truth
- [x] Custom HNSW + recall@k validation against brute force, saved/loaded index
- [x] Generation wrapper, RAG pipeline, FastAPI endpoint, tests
- [x] Cross-pipeline latency profiling
- [x] Docker image
- [ ] Deployed demo (HF Spaces)

### v2

- [ ] Large-scale HNSW vs. FAISS benchmark (SIFT1M or GloVe): recall, latency, build time, memory
- [ ] C++ port of the HNSW hot path
- [ ] Replace torch pooling with numpy and drop torch from the serving image

### Considered, Deliberately Deferred

These belong to a search-relevance project, and adding them here would dilute the focus:

- Hybrid retrieval (BM25 + dense), reranking
- Formal retrieval-quality eval harness (MRR, Precision@k). The recall@k check above is a correctness test, not this.
- AST-aware chunking
- Swappable vector-store backends (pgvector, etc.)

## Run It

```bash
docker build -t retrieval-engine .
docker run --rm -p 7860:7860 --env-file .env retrieval-engine
curl -s localhost:7860/health
```

`.env` needs `GEMINI_API_KEY` (see `.env.example`). `GEMINI_MODEL` is optional.

```bash
uv run pytest                                                   # tests
uv run --env-file .env python -m scripts.profile_rag            # latency profile (server running)
```

## Stack

Python, ONNX Runtime, `optimum`, FastAPI, Docker, Gemini API.