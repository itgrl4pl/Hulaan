"""
Explanation stability utilities (bootstrap top-k overlap).

Primary stability logic lives in explainability.explain_and_check_stability;
this module provides standalone helpers for reuse.
"""

from __future__ import annotations

import numpy as np


def top_k_overlap(rankings: list[set[int]], reference: set[int], k: int = 10) -> float:
    """Mean Jaccard-style overlap of top-k feature sets against a reference."""
    if not rankings:
        return 0.0
    overlaps = [len(reference & r) / k for r in rankings]
    return float(np.mean(overlaps))


def bootstrap_stability_score(
    importance_matrix: np.ndarray, n_bootstrap: int = 20, k: int = 10, seed: int = 42
) -> tuple:
    """
    Given a (n_samples, n_features) absolute-importance matrix, compute
    mean top-k feature-set overlap under bootstrap resampling.
    Returns (mean_overlap, std_overlap, list_of_overlaps).
    """
    rng = np.random.RandomState(seed)
    n = importance_matrix.shape[0]
    global_imp = importance_matrix.mean(axis=0)
    ref = set(np.argsort(global_imp)[::-1][:k].tolist())

    overlaps = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        imp_b = importance_matrix[idx].mean(axis=0)
        top_b = set(np.argsort(imp_b)[::-1][:k].tolist())
        overlaps.append(len(ref & top_b) / k)

    return float(np.mean(overlaps)), float(np.std(overlaps)), overlaps
