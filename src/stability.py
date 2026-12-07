"""
Explanation-stability utilities.

The stability metric is the TRUE Jaccard similarity between top-k feature sets:

    J(A, B) = |A ∩ B| / |A ∪ B|

The previous implementation in this repository returned |A ∩ B| / k, which is
the "retrieval-style" top-k hit rate, not the Jaccard index. Both are reported
separately so the manuscript can never mislabel one as the other.

Configuration (manuscript Section 3.5):
  * top-k  = 10
  * 20 bootstrap resamples
  * random seed 42
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def jaccard_similarity(a: set, b: set) -> float:
    """True Jaccard similarity J(A,B) = |A∩B| / |A∪B|."""
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def top_k_hit_rate(a: set, b: set, k: int) -> float:
    """Top-k overlap / hit rate |A ∩ B| / k. NOT a Jaccard index."""
    if k <= 0:
        return 0.0
    return len(a & b) / k


def top_k_overlap(rankings: list[set[int]], reference: set[int], k: int = 10) -> float:
    """
    Backwards-compatible helper.

    Retained with its ORIGINAL semantics (|A ∩ B| / k) so existing callers keep
    working, but it is explicitly NOT a Jaccard index. New code must use
    `jaccard_similarity` or `explanation_stability`.
    """
    if not rankings:
        return 0.0
    return float(np.mean([top_k_hit_rate(reference, r, k) for r in rankings]))


def explanation_stability(
    shap_values: np.ndarray,
    top_k: int = 10,
    n_bootstrap: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Bootstrap explanation stability for the top-k SHAP feature set.

    * `shap_values` is the (n_test_instances, n_features) SHAP value matrix.
    * The reference top-k set is derived from the full-sample mean absolute
      SHAP importance.
    * Each bootstrap resample draws test instances with replacement, recomputes
      the top-k set, and is compared to the reference with BOTH the true
      Jaccard similarity and the top-k hit rate.

    Returns one row per bootstrap resample plus the reference row.
    """
    shap_values = np.asarray(shap_values)
    n, p = shap_values.shape
    ref_idx = np.argsort(np.abs(shap_values).mean(axis=0))[::-1][:top_k]
    ref_set = set(ref_idx.tolist())

    rng = np.random.RandomState(seed)
    rows = []
    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        imp_b = np.abs(shap_values[idx]).mean(axis=0)
        top_b = set(np.argsort(imp_b)[::-1][:top_k].tolist())
        rows.append(
            {
                "resample": b,
                "jaccard_similarity": jaccard_similarity(ref_set, top_b),
                "top_k_hit_rate": top_k_hit_rate(ref_set, top_b, top_k),
                "n_intersection": len(ref_set & top_b),
                "n_union": len(ref_set | top_b),
            }
        )
    return pd.DataFrame(rows)


def summarise_stability(stability_df: pd.DataFrame, top_k: int, seed: int) -> dict:
    """Mean, sd and 95% percentile CI of the bootstrap Jaccard similarities."""
    from .config import EXPERIMENT

    j = stability_df["jaccard_similarity"].to_numpy(dtype=float)
    alpha = EXPERIMENT.ci_alpha
    lo, hi = np.percentile(j, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "top_k": int(top_k),
        "n_bootstrap": int(len(stability_df)),
        "seed": int(seed),
        "metric": "Jaccard similarity = |A ∩ B| / |A ∪ B|",
        "mean_jaccard": float(j.mean()),
        "std_jaccard": float(j.std(ddof=1)) if len(j) > 1 else 0.0,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "ci_level": 1 - alpha,
        "mean_top_k_hit_rate": float(stability_df["top_k_hit_rate"].mean()),
    }
