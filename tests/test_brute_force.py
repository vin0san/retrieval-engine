import numpy as np
from src.index.brute_force import brute_force_search


def test_brute_force_exact_match():
    # 3 dummy normalized 4D vectors
    corpus = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # idx 0
            [0.0, 1.0, 0.0, 0.0],  # idx 1
            [0.0, 0.0, 1.0, 0.0],  # idx 2
        ]
    )
    # Query identical to idx 1
    query = np.array([0.0, 1.0, 0.0, 0.0])

    top_k = brute_force_search(query, corpus, k=2)

    assert len(top_k) == 2
    assert top_k[0] == 1  # Exact match must be rank 1
    assert top_k[1] in [0, 2]  # Remaining orthogonal candidates