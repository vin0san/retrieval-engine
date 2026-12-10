# retrieval-engine

A retrieval-augmented QA system over technical documentation, built to demonstrate
inference-serving and ANN systems engineering, not framework-wrapper fluency.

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
| Generation | — | Thin LLM API wrapper (deliberately minimal) |
| Serving | — | FastAPI, Docker |

## Corpus

ONNX Runtime and vLLM documentation (plain Markdown, chosen to avoid
PDF/AST-parsing detours that don't serve the core goal).

- 393 documents (216 vLLM, 177 ONNX Runtime)
- 7,190 chunks after removing 4 exact duplicates
- chunk size: 15–253 tokens, average ~145

A doc corpus this size is enough for a working retrieval demo, but too small for
a meaningful latency comparison. Brute-force search over ~7K vectors is already
a few milliseconds. The large-scale HNSW vs. FAISS benchmark in v2 will use a
public ANN dataset instead.

## Architecture

```text
Built:
  Markdown docs → Loader → Chunker → chunks.json
  chunks.json → Batched ONNX (INT8) embedding → embeddings.npy
  embeddings.npy → HNSW index (+ brute-force ground truth)

Planned:
  query → embed → HNSW search → LLM generation → answer (FastAPI)
```

## Results So Far

**Ingestion**
- Frontmatter removal and code-fence-aware paragraph splitting
- Token-aware chunking with the `bge-small-en-v1.5` tokenizer
- Hard 256-token budget, verified on every chunk

**Embedding pipeline**
- ONNX export matches PyTorch: max absolute difference ~1.3e-7
- INT8 dynamic quantization: 133 MB → 33.8 MB (~3.9x smaller)
- FP32 vs. INT8 cosine similarity: 0.988–0.994 (5 sample texts)
- Quantized model hosted on the HuggingFace Hub (`vin0san/bge-small-onnx-quantized`)

**HNSW (from scratch, simple neighbor selection, M=16, ef_construction=200)**

| Metric | Result |
|---|---|
| Recall@10 vs. brute force (ef_search=50) | 99.33% |
| Queries | 30 (5 hand-written, 25 sampled from the corpus) |
| Index build time | 31.8 s (~226 inserts/sec, pure Python) |
| Avg search time | HNSW 3.4 ms, brute force 4.4 ms |

Notes on reading these numbers:
- 25 of the 30 queries are chunk texts from the corpus itself, so they are easier than real user questions.
- At ~7K vectors, HNSW and vectorized brute force are comparable in speed.
  This is expected. A real speed comparison needs far more vectors (v2).
- On a synthetic 3,000-vector test, recall@1 rose from 0.80 at ef_search=1 to 1.00 at ef_search≥25.

## Roadmap

### v1

- [x] Markdown ingestion + chunking
- [x] ONNX export validated against PyTorch, INT8 quantization, batched embedding
- [x] Brute-force ground truth
- [x] Custom HNSW + recall@k validation against brute force
- [ ] Cross-pipeline profiling (embed / search / generation), including FP32 vs. INT8 embedding throughput
- [ ] Thin generation wrapper
- [ ] FastAPI serving, Docker, deployed demo

### v2

- [ ] Large-scale HNSW vs. FAISS benchmark (SIFT1M or GloVe): recall, latency, build time, memory
- [ ] C++ port of the HNSW hot path

### Considered, Deliberately Deferred

These belong to a search-relevance project, and adding them here would dilute the focus:

- Hybrid retrieval (BM25 + dense), reranking
- Formal retrieval-quality eval harness (MRR, Precision@k). The recall@k check above is a correctness test, not this.
- AST-aware chunking
- Swappable vector-store backends (pgvector, etc.)

## Stack

Python, ONNX Runtime, `optimum`, FastAPI (planned), Docker (planned).