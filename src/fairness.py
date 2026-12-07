"""
Fairness auditing over multiple demographic groups (Gender, Age_Group).

Fairness is evaluated on the pre-specified demographic variables:
  * IBM age groups : 18-29, 30-39, 40-49, 50+
  * Saudi age groups: 21-30, 31-40, 41-50, 51-60
  * Gender         : Male, Female (dataset values; see normalisation below)

For multiple groups we compute the disparity DIRECTLY from per-group rates so
the formulas are explicit and auditable, and we cross-check against fairlearn's
`demographic_parity_difference` / `equalized_odds_difference` (method=
"between_groups", agg="worst_case") to confirm they return the same quantity.

Metrics (max - min across all observed groups):
  * Demographic parity difference (DPD)      = max selection rate - min selection rate
  * Equal opportunity difference (EO diff)   = max TPR - min TPR
  * Equalized odds disparity                 = max( TPR disparity, FPR disparity )

Permutation test (Section 4.5):
  * H0: the protected attribute carries no information about the model's
    predictions; i.e. the observed DPD is no larger than DPDs obtained by
    randomly permuting group labels while holding predictions fixed.
  * 1,000 permutations, seed 42, alpha 0.05, p = (1 + #{|DPD_perm| >= |DPD_obs|}) / (B + 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from sklearn.metrics import accuracy_score

from .config import EXPERIMENT, SEEDS

EXPECTED_GENDER = ("Male", "Female")


def _normalise_gender(series: pd.Series) -> pd.Series:
    """Normalise Gender to {'Male','Female'} (the Saudi file has trailing spaces)."""
    return series.astype(str).str.strip().replace({"M": "Male", "F": "Female"})


def per_group_rates(y_true, y_pred, groups) -> pd.DataFrame:
    """
    Per-group n, positive prediction rate (selection rate), TPR, FPR, accuracy.

    TPR/FPR are NaN when a group contains no positives / no negatives, and are
    ignored by the disparity formulas (documented in the output as well).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = pd.Series(groups).reset_index(drop=True)

    rows = []
    for g in groups.dropna().unique():
        mask = (groups == g).to_numpy()
        yt, yp = y_true[mask], y_pred[mask]
        n = int(mask.sum())
        pos = yt == 1
        neg = yt == 0
        rows.append(
            {
                "subgroup": g,
                "n": n,
                "n_positive": int(pos.sum()),
                "n_negative": int(neg.sum()),
                "positive_prediction_rate": float(yp.mean()) if n else np.nan,
                "tpr": float(yp[pos].mean()) if pos.sum() else np.nan,
                "fpr": float(yp[neg].mean()) if neg.sum() else np.nan,
                "accuracy": float(accuracy_score(yt, yp)) if n else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("subgroup").reset_index(drop=True)


def disparity_summary(per_group: pd.DataFrame) -> dict:
    """max - min disparity formulas across groups, ignoring NaN groups."""
    sel = per_group["positive_prediction_rate"].dropna()
    tpr = per_group["tpr"].dropna()
    fpr = per_group["fpr"].dropna()
    dpd = float(sel.max() - sel.min())
    tpr_disp = float(tpr.max() - tpr.min())
    fpr_disp = float(fpr.max() - fpr.min())
    return {
        "dpd": dpd,
        "eo_difference": tpr_disp,
        "fpr_difference": fpr_disp,
        "equalized_odds_disparity": float(max(tpr_disp, fpr_disp)),
        "n_groups_with_defined_tpr": int(tpr.size),
        "n_groups_with_defined_fpr": int(fpr.size),
    }


def fairness_check(name, y_true, y_pred, sensitive_series, sensitive_col) -> tuple[pd.DataFrame, dict]:
    """
    Per-group rates + direct disparity formulas, cross-checked against fairlearn.

    Returns (per_group DataFrame, disparity dict including a fairlearn cross-check).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if sensitive_col == "Gender":
        groups = _normalise_gender(sensitive_series)
    else:
        groups = pd.Series(sensitive_series).astype(str).str.strip()

    per_group = per_group_rates(y_true, y_pred, groups)
    summary = disparity_summary(per_group)

    # Cross-check our explicit formulas against fairlearn.
    fl_dpd = demographic_parity_difference(
        y_true, y_pred, sensitive_features=groups, method="between_groups"
    )
    fl_eod = equalized_odds_difference(
        y_true, y_pred, sensitive_features=groups, method="between_groups", agg="worst_case"
    )
    summary["fairlearn_dpd"] = float(fl_dpd)
    summary["fairlearn_eod"] = float(fl_eod)
    summary["dpd_matches_fairlearn"] = bool(abs(summary["dpd"] - fl_dpd) < 1e-9)
    summary["eod_matches_fairlearn"] = bool(abs(summary["eo_difference"] - fl_eod) < 1e-9)
    summary["sensitive_attribute"] = sensitive_col
    summary["groups_evaluated"] = "|".join(map(str, per_group["subgroup"].tolist()))
    return per_group, summary


def fairness_permutation_test(
    y_true, y_pred, sensitive_series, sensitive_col
) -> tuple[dict, np.ndarray]:
    """
    Permutation test on the observed DPD.

    H0: predictions are independent of group membership (permute group labels).
    Statistic: |DPD|. p = (1 + #{|DPD_perm| >= |DPD_obs|}) / (B + 1).
    """
    n_perm = EXPERIMENT.fairness_n_permutations
    alpha = EXPERIMENT.fairness_alpha
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if sensitive_col == "Gender":
        groups = _normalise_gender(sensitive_series).to_numpy()
    else:
        groups = pd.Series(sensitive_series).astype(str).str.strip().to_numpy()

    def dpd_of(g):
        sel = pd.Series([y_pred[g == gg].mean() for gg in np.unique(g)])
        return float(sel.max() - sel.min())

    observed = dpd_of(groups)
    rng = np.random.RandomState(SEEDS.permutation_seed)
    null = np.array(
        [dpd_of(rng.permutation(groups)) for _ in range(n_perm)]
    )
    p_value = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (n_perm + 1))
    return {
        "test": "DPD permutation test",
        "null_hypothesis": (
            "H0: the model's predictions are independent of the protected attribute; "
            "the observed |DPD| is no larger than DPDs from randomly permuted group labels."
        ),
        "sensitive_attribute": sensitive_col,
        "observed_dpd": float(observed),
        "observed_abs_dpd": float(abs(observed)),
        "p_value": p_value,
        "n_permutations": int(n_perm),
        "alpha": float(alpha),
        "significant_at_alpha": bool(p_value < alpha),
        "permutation_seed": SEEDS.permutation_seed,
        "null_dpd_mean": float(null.mean()),
        "null_dpd_std": float(null.std(ddof=1)),
    }, null


def run_fairness_suite(name, y_true, y_pred, X_test, sensitive_cols) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full fairness suite over every sensitive column.

    Returns:
      subgroup_df  : one row per (attribute, subgroup) with n / rates / disparities
      permtest_df  : one row per attribute with the permutation test result
    """
    subgroup_rows = []
    perm_rows = []
    for col in sensitive_cols:
        if col not in X_test.columns:
            print(f"[Fairness] '{col}' not present in test data - skipped.")
            continue
        per_group, summary = fairness_check(name, y_true, y_pred, X_test[col], col)
        for _, r in per_group.iterrows():
            subgroup_rows.append(
                {
                    "model": name,
                    "protected_attribute": col,
                    "subgroup": r["subgroup"],
                    "subgroup_count": int(r["n"]),
                    "n_positive": int(r["n_positive"]),
                    "n_negative": int(r["n_negative"]),
                    "positive_prediction_rate": r["positive_prediction_rate"],
                    "tpr": r["tpr"],
                    "fpr": r["fpr"],
                    "accuracy": r["accuracy"],
                    "dpd": summary["dpd"],
                    "eo_difference": summary["eo_difference"],
                    "fpr_difference": summary["fpr_difference"],
                    "equalized_odds_disparity": summary["equalized_odds_disparity"],
                }
            )
        print(
            f"\n[Fairness] {name} by {col} (groups: {summary['groups_evaluated']}): "
            f"DPD={summary['dpd']:.4f}  EO-diff={summary['eo_difference']:.4f}  "
            f"EO-disparity={summary['equalized_odds_disparity']:.4f}  "
            f"(fairlearn DPD match={summary['dpd_matches_fairlearn']})"
        )

        perm, null = fairness_permutation_test(y_true, y_pred, X_test[col], col)
        perm["model"] = name
        perm_rows.append(perm)
        print(
            f"[Fairness] permutation test {col}: observed DPD={perm['observed_dpd']:.4f}, "
            f"p={perm['p_value']:.4f} (B={perm['n_permutations']}, alpha={perm['alpha']})"
        )

    return pd.DataFrame(subgroup_rows), pd.DataFrame(perm_rows)
