import json
import logging
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

from src.embed.loader import load_embedding_model
from src.embed.batch_embed import embed_query
from src.index.brute_force import brute_force_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# explicitly if model is downloaded locally
# MODEL_DIR = Path("models/onnx/bge-small-onnx-quantized")

EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
CHUNKS_PATH = Path("data/processed/chunks.json")


def run_test_retrieval():
    logger.info(f"Loading INT8 ONNX model from huggingface repo. ...")
    ort_model, tokenizer = load_embedding_model()

    logger.info(f"Loading corpus embeddings from {EMBEDDINGS_PATH}...")
    corpus_embeddings = np.load(EMBEDDINGS_PATH)

    logger.info(f"Loading document chunks from {CHUNKS_PATH}...")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Test query relevant to vLLM / ONNX Runtime architecture
    query_text = "How does PagedAttention manage KV cache memory fragmentation?"
    logger.info(f"\nQUERY: '{query_text}'\n")

    query_vec = embed_query(query_text, ort_model, tokenizer)
    top_k_indices = brute_force_search(query_vec, corpus_embeddings, k=3)

    print("=" * 80)
    print("                    GROUND TRUTH BRUTE-FORCE RESULTS                      ")
    print("=" * 80)

    for rank, idx in enumerate(top_k_indices, 1):
        chunk = chunks[idx]
        score = np.dot(corpus_embeddings[idx], query_vec)
        print(f"\n[RANK {rank}] Score: {score:.4f} | Source: {chunk['source']} ({chunk['relative_path']})")
        print(f"Heading: {chunk['heading']}")
        print("-" * 80)
        print(chunk["text"])
        print("-" * 80)


if __name__ == "__main__":
    run_test_retrieval()