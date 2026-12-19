import json
import logging
import pickle
import time
from pathlib import Path
import numpy as np

from src.embed.batch_embed import embed_query
from src.embed.loader import load_embedding_model
from src.index.hnsw import HNSW
from src.server.generate import generate_answer

logger = logging.getLogger(__name__)

CHUNKS_PATH = Path("data/processed/chunks.json")
EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
INDEX_PATH = Path("data/processed/hnsw_index.pkl")


class RAGPipeline:
    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
        index_path: Path = INDEX_PATH,
        M: int = 16,
        ef_construction: int = 200,
    ):
        self.chunks_path = chunks_path
        self.embeddings_path = embeddings_path
        self.index_path = index_path
        self.M = M
        self.ef_construction = ef_construction

        self.chunks: list[dict] = []
        self.ort_model = None
        self.tokenizer = None
        self.index: HNSW | None = None

    def _load_or_build_index(self, corpus: np.ndarray) -> HNSW:
        if self.index_path.exists():
            try:
                index = HNSW.load_index(
                    self.index_path, corpus, self.M, self.ef_construction
                )
                logger.info("Loaded HNSW index from %s", self.index_path)
                return index
            except (ValueError, KeyError, EOFError, pickle.UnpicklingError) as e:
                logger.warning("Saved index unusable (%s). Rebuilding.", e)

        logger.info("Building HNSW index (%d vectors, dim=%d)...", len(corpus), corpus.shape[1])
        index = HNSW(
            dim=corpus.shape[1],
            M=self.M,
            ef_construction=self.ef_construction,
            seed=42,
        )
        for idx in range(len(corpus)):
            index.insert(idx, corpus[idx])
        index.save_index(self.index_path)
        logger.info("Saved HNSW index to %s", self.index_path)
        return index

    def load(self) -> None:
        """Load chunks, embeddings, ONNX model, and persisted HNSW graph once at startup."""
        t0 = time.perf_counter()

        logger.info("Loading chunks from %s...", self.chunks_path)
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        logger.info("Loading embeddings from %s...", self.embeddings_path)
        corpus = np.load(self.embeddings_path)
        n_samples, _ = corpus.shape

        if len(self.chunks) != n_samples:
            raise ValueError(
                f"Index mismatch: {len(self.chunks)} chunks vs {n_samples} embeddings."
            )

        logger.info("Loading INT8 ONNX embedding model...")
        self.ort_model, self.tokenizer = load_embedding_model()

        self.index = self._load_or_build_index(corpus)

        # Warm-up pass so the first real request isn't skewed by ONNX initialization
        _ = embed_query("warm-up", self.ort_model, self.tokenizer)

        logger.info("RAGPipeline ready in %.2fs.", time.perf_counter() - t0)

    def query(
        self,
        question: str,
        k: int = 5,
        ef_search: int = 50,
        include_text: bool = True,
    ) -> dict:
        """Run embed -> retrieve -> generate and return answer, sources, and stage timings.

        Raises:
            RuntimeError: if load() has not been called yet.
            GenerationError: if the upstream LLM call fails (caller maps to HTTP 502).
        """
        if self.index is None or self.ort_model is None or self.tokenizer is None:
            raise RuntimeError("Pipeline not initialized. Call load() first.")

        t0 = time.perf_counter()
        q_vec = embed_query(question, self.ort_model, self.tokenizer)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        top_indices = self.index.search(q_vec, k=k, ef_search=ef_search)
        search_ms = (time.perf_counter() - t1) * 1000.0

        retrieved_chunks = [self.chunks[idx] for idx in top_indices]

        answer, gen_sec = generate_answer(question, retrieved_chunks)
        gen_ms = gen_sec * 1000.0

        sources = []
        for rank, chunk in enumerate(retrieved_chunks, start=1):
            entry = {
                "id": rank,
                "source": chunk.get("source", "unknown"),
                "relative_path": chunk.get("relative_path", ""),
                "heading": chunk.get("heading", ""),
            }
            if include_text:
                entry["text"] = chunk.get("text", "")
            sources.append(entry)

        return {
            "answer": answer,
            "sources": sources,
            "timings_ms": {
                "embed_ms": round(embed_ms, 2),
                "search_ms": round(search_ms, 2),
                "gen_ms": round(gen_ms, 2),
                "sum_stages_ms": round(embed_ms + search_ms + gen_ms, 2),
            },
        }