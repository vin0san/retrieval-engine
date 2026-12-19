import numpy as np
import pytest

from src.index.hnsw import HNSW


def _unit_vectors(n=200, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def saved(tmp_path):
    vectors = _unit_vectors()
    index = HNSW(dim=32, M=8, ef_construction=50, seed=42)
    for i, v in enumerate(vectors):
        index.insert(i, v)
    path = tmp_path / "idx.pkl"
    index.save_index(path)
    return index, vectors, path


def test_roundtrip_gives_same_results(saved):
    index, vectors, path = saved
    loaded = HNSW.load_index(path, vectors, expected_M=8, expected_ef_construction=50)
    for q in vectors[:20]:
        assert index.search(q, k=10, ef_search=50) == loaded.search(q, k=10, ef_search=50)


def test_rejects_wrong_M(saved):
    _, vectors, path = saved
    with pytest.raises(ValueError):
        HNSW.load_index(path, vectors, expected_M=16, expected_ef_construction=50)


def test_rejects_wrong_vector_count(saved):
    _, vectors, path = saved
    with pytest.raises(ValueError):
        HNSW.load_index(path, vectors[:100], expected_M=8, expected_ef_construction=50)


def test_rejects_changed_vectors(saved):
    _, vectors, path = saved
    changed = vectors.copy()
    changed[0] = -changed[0]
    with pytest.raises(ValueError):
        HNSW.load_index(path, changed, expected_M=8, expected_ef_construction=50)