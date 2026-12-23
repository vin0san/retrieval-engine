"""Build-time script: fetch data, warm the model cache, build and save the HNSW index."""

from huggingface_hub import snapshot_download

from src.server.pipeline import RAGPipeline

DATASET_REPO = "vin0san/retrieval-engine-data"


def download_data() -> None:
    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir="data/processed",
        allow_patterns=["chunks.json", "embeddings.npy"],
    )


def main() -> None:
    download_data()
    RAGPipeline().load()


if __name__ == "__main__":
    main()