"""
Predictive metrics, bootstrap CIs, leakage-free calibration (ECE / Brier),
and statistical testing.

Methodological guarantees implemented here:

1. METRICS — every model on every dataset is scored with accuracy, precision,
   recall, F1, balanced accuracy, ROC-AUC, PR-AUC and Brier score, all computed
   on the untouched holdout test set.

2. BOOTSTRAP CIs — 1,000 resamples of the independent holdout test set with
   `bootstrap_seed`. Confidence intervals are percentile CIs and are only
   labelled "95% CI" when actually computed.

3. CALIBRATION — isotonic regression fitted with `CalibratedClassifierCV`
   *inside* the training data only (`cv=5` over X_train/y_train). The holdout
   test labels are never used to fit the calibrator, never used to select a
   decision threshold, and never used for any tuning.

4. ECE — 10 equal-width bins over [0, 1] (`np.linspace(0, 1, 11)`). Bin-level
   data is saved so the calibration figure can be regenerated exactly.

5. STATISTICAL TESTS — McNemar is applied only to paired binary predictions on
   the same holdout observations. Continuous metrics (AUC, PR-AUC, Brier) are
   compared with a paired bootstrap over test observations, never McNemar.
   Friedman + Nemenyi is reported over repeated CV blocks, not over individual
   folds, and the statistical unit is documented in the output.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .config import EXPERIMENT, SEEDS
from .models import RANDOM_SEED  # noqa: F401  (re-exported for backwards compatibility)

_CALIBRATION_METHODS = ("isotonic", "sigmoid")
_CONTINUOUS_METRICS = ("roc_auc", "pr_auc", "brier")

METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
    "brier",
)


def _as_float(value: Any) -> float:
    """Safely coerce a scalar (numpy/py scalar, Series, ndarray item) to float."""
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def compute_all_metrics(y_true, y_pred, y_proba) -> dict:
    """All eight required metrics, computed from explicit predictions/probabilities."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def evaluate(name, model, X_test, y_test, results: dict) -> np.ndarray:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    results[name] = compute_all_metrics(y_test, y_pred, y_proba)
    return y_proba


# ---------------------------------------------------------------------------
# Expected Calibration Error (10 equal-width bins)
# ---------------------------------------------------------------------------
def calibration_bin_data(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    """
    Bin-level calibration table using EQUAL-WIDTH bins over [0, 1].

    Bins are `np.linspace(0, 1, n_bins + 1)`; the final bin is closed on the
    right so a probability of exactly 1.0 is counted.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.asarray(y_proba, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (y_proba >= lo) & (y_proba < hi)
        else:
            mask = (y_proba >= lo) & (y_proba <= hi)
        n = int(mask.sum())
        rows.append(
            {
                "bin_index": i,
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "n": n,
                "mean_predicted_probability": float(y_proba[mask].mean()) if n else np.nan,
                "observed_frequency": float(y_true[mask].mean()) if n else np.nan,
                "absolute_gap": (
                    abs(float(y_true[mask].mean() - y_proba[mask].mean())) if n else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, y_proba, n_bins: int = 10) -> float:
    """
    ECE = sum_b (n_b / N) * |observed_frequency_b - mean_predicted_probability_b|

    Binning: EQUAL-WIDTH (10 bins spanning [0, 1]). See `calibration_bin_data`.
    """
    bins = calibration_bin_data(y_true, y_proba, n_bins=n_bins)
    n_total = bins["n"].sum()
    if n_total == 0:
        return float("nan")
    return float((bins["n"] / n_total * bins["absolute_gap"]).sum())


# ---------------------------------------------------------------------------
# Calibration (leakage-free: fitted on training data only)
# ---------------------------------------------------------------------------
def apply_posthoc_calibration(
    name, model, X_train, y_train, X_test, y_test, method: str | None = None
):
    """
    Post-hoc isotonic recalibration using TRAINING data only.

    `CalibratedClassifierCV(estimator=model, method=..., cv=5)` is fitted on
    (X_train, y_train). Internally imblearn re-fits the underlying pipeline on
    each of the 5 training folds (so SMOTE and preprocessing are refitted
    per fold, never on the holdout test set), and the fold-wise out-of-fold
    predictions are the only data used to fit the isotonic mapping.
    """
    raw_method = str(method or EXPERIMENT.calibration_method)
    if raw_method not in _CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method: {raw_method!r} "
            f"(expected one of {_CALIBRATION_METHODS})"
        )
    calibrator_method: Literal["sigmoid", "isotonic"] = (
        "isotonic" if raw_method == "isotonic" else "sigmoid"
    )
    n_bins = EXPERIMENT.ece_n_bins
    n_cal_folds = EXPERIMENT.calibration_cv

    y_proba_before = np.asarray(model.predict_proba(X_test)[:, 1])
    ece_before = expected_calibration_error(y_test, y_proba_before, n_bins)
    brier_before = float(brier_score_loss(y_test, y_proba_before))

    calibrated = CalibratedClassifierCV(
        estimator=model,
        method=calibrator_method,
        cv=StratifiedKFold(
            n_splits=n_cal_folds,
            shuffle=True,
            random_state=SEEDS.cv_seed,
        ),
    )
    calibrated.fit(X_train, y_train)

    y_proba_after = np.asarray(calibrated.predict_proba(X_test)[:, 1])
    ece_after = expected_calibration_error(y_test, y_proba_after, n_bins)
    brier_after = float(brier_score_loss(y_test, y_proba_after))

    print(f"\n[Post-hoc calibration] {name} ({calibrator_method}, fitted on TRAIN only):")
    print(f"    ECE:   {ece_before:.4f} -> {ece_after:.4f}")
    print(f"    Brier: {brier_before:.4f} -> {brier_after:.4f}")

    report = {
        "dataset": name.split("::")[0] if "::" in name else None,
        "model": name.split("::")[-1],
        "calibration_method": calibrator_method,
        "calibration_fitted_on": (
            f"training set only ({n_cal_folds}-fold, out-of-fold predictions)"
        ),
        "ece_n_bins": n_bins,
        "ece_binning": EXPERIMENT.ece_binning,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "roc_auc_before": float(roc_auc_score(y_test, y_proba_before)),
        "roc_auc_after": float(roc_auc_score(y_test, y_proba_after)),
    }
    bins_before = calibration_bin_data(y_test, y_proba_before, n_bins)
    bins_before.insert(0, "stage", "before_calibration")
    bins_before.insert(0, "model", report["model"])
    bins_after = calibration_bin_data(y_test, y_proba_after, n_bins)
    bins_after.insert(0, "stage", "after_calibration")
    bins_after.insert(0, "model", report["model"])
    return calibrated, report, pd.concat([bins_before, bins_after], ignore_index=True)


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals (percentile method)
# ---------------------------------------------------------------------------
def _score_from_sample(y_true, y_pred, y_proba, metric: str):
    if metric == "roc_auc":
        return roc_auc_score(y_true, y_proba)
    if metric == "pr_auc":
        return average_precision_score(y_true, y_proba)
    if metric == "brier":
        return brier_score_loss(y_true, y_proba)
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    if metric == "precision":
        return precision_score(y_true, y_pred, zero_division=0)
    if metric == "recall":
        return recall_score(y_true, y_pred, zero_division=0)
    if metric == "f1":
        return f1_score(y_true, y_pred, zero_division=0)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    raise ValueError(f"unknown metric: {metric}")


def bootstrap_confidence_intervals(
    y_true, y_pred, y_proba, n_boot: int | None = None, alpha: float | None = None
) -> pd.DataFrame:
    """
    Percentile bootstrap CIs over the INDEPENDENT holdout test set.

    Resamples observations (rows) with replacement; metrics that require both
    classes discard degenerate resamples (a ValueError from sklearn), which is
    recorded via `n_bootstrap_valid`. The SAME set of resampled indices is used
    for every metric so the CIs are mutually consistent.
    """
    n_boot = n_boot or EXPERIMENT.n_bootstrap_ci
    alpha = alpha if alpha is not None else EXPERIMENT.ci_alpha

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    rng = np.random.RandomState(SEEDS.bootstrap_seed)
    boot_indices = [rng.choice(n, size=n, replace=True) for _ in range(n_boot)]

    rows = []
    for metric in METRIC_KEYS:
        scores = []
        for idx in boot_indices:
            try:
                scores.append(
                    _score_from_sample(y_true[idx], y_pred[idx], y_proba[idx], metric)
                )
            except ValueError:
                continue
        if not scores:
            continue
        scores = np.asarray(scores, dtype=float)
        lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append(
            {
                "metric": metric,
                "point_estimate": float(
                    _score_from_sample(y_true, y_pred, y_proba, metric)
                ),
                "bootstrap_mean": float(scores.mean()),
                "ci_lower": float(lo),
                "ci_upper": float(hi),
                "ci_level": 1 - alpha,
                "ci_method": "percentile bootstrap",
                "n_bootstrap_requested": int(n_boot),
                "n_bootstrap_valid": int(len(scores)),
                "bootstrap_seed": SEEDS.bootstrap_seed,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def mcnemar_test(name_a, y_pred_a, name_b, y_pred_b, y_test) -> dict:
    """
    McNemar test on PAIRED BINARY PREDICTIONS on the same holdout observations.

    This test is valid ONLY for paired binary predictions (correct/incorrect).
    It is never used for continuous metrics such as AUC, PR-AUC or Brier.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    correct_a = np.asarray(y_pred_a) == np.asarray(y_test)
    correct_b = np.asarray(y_pred_b) == np.asarray(y_test)
    n01 = int(np.sum(correct_a & ~correct_b))  # a right, b wrong
    n10 = int(np.sum(~correct_a & correct_b))  # b right, a wrong
    n11 = int(np.sum(correct_a & correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))
    table = [[n11, n01], [n10, n00]]
    result = cast(Any, mcnemar(table, exact=(n01 + n10 < 25), correction=True))
    # statsmodels returns a `_Bunch` (attribute access only, not subscriptable);
    # _as_float handles both scalar and array-valued statistics.
    statistic = _as_float(result.statistic)
    p_value = _as_float(result.pvalue)
    out = {
        "test": "McNemar",
        "model_a": name_a,
        "model_b": name_b,
        "statistical_unit": "holdout test observation (paired predictions)",
        "n_paired_observations": int(len(y_test)),
        "n_both_correct": n11,
        "n_a_correct_b_wrong": n01,
        "n_b_correct_a_wrong": n10,
        "n_both_wrong": n00,
        "statistic": statistic,
        "p_value": p_value,
    }
    return out


def paired_bootstrap_metric_test(
    name_a, proba_a, name_b, proba_b, y_test, metric: str = "roc_auc",
    n_boot: int | None = None, alpha: float | None = None,
) -> dict:
    """
    Two-sided paired bootstrap test on a CONTINUOUS metric (AUC / PR-AUC / Brier).

    Each resample draws test observations once and the SAME indices are applied
    to both models, preserving the pairing. McNemar is not applicable here, so
    it is not used for these metrics.
    """
    if metric not in _CONTINUOUS_METRICS:
        raise ValueError(
            f"paired_bootstrap_metric_test supports only continuous metrics "
            f"{_CONTINUOUS_METRICS}; got {metric!r}. Use mcnemar_test for paired "
            f"binary predictions."
        )
    n_boot = n_boot or EXPERIMENT.n_bootstrap_ci
    alpha = alpha if alpha is not None else EXPERIMENT.ci_alpha
    y_true = np.asarray(y_test)
    proba_a = np.asarray(proba_a, dtype=float)
    proba_b = np.asarray(proba_b, dtype=float)
    n = len(y_true)

    # Continuous metrics only depend on probabilities; y_pred slot is unused.
    observed = _score_from_sample(y_true, proba_a, proba_a, metric) - _score_from_sample(
        y_true, proba_b, proba_b, metric
    )

    rng = np.random.RandomState(SEEDS.bootstrap_seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            sa = _score_from_sample(y_true[idx], proba_a[idx], proba_a[idx], metric)
            sb = _score_from_sample(y_true[idx], proba_b[idx], proba_b[idx], metric)
        except ValueError:
            continue
        diffs.append(sa - sb)
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        lo = hi = p_value = float("nan")
    else:
        lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        p_value = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {
        "test": f"paired bootstrap ({metric})",
        "model_a": name_a,
        "model_b": name_b,
        "statistical_unit": "holdout test observation (paired predictions)",
        "n_paired_observations": int(n),
        "metric": metric,
        "observed_difference_a_minus_b": float(observed),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "ci_level": 1 - alpha,
        "p_value": p_value,
        "n_bootstrap_valid": int(len(diffs)),
        "bootstrap_seed": SEEDS.bootstrap_seed,
    }


def repeated_cv_scores(model, X_train, y_train, n_repeats: int = 5) -> np.ndarray:
    """
    Repeated stratified CV ROC-AUC.

    Returns shape (n_repeats, n_splits). The Friedman test below uses the
    REPEATED-BLOCK MEAN per model as the experimental unit, not the individual
    folds, because CV folds of a single split are not independent replicates of
    the model-selection process.
    """
    per_repeat = []
    for r in range(n_repeats):
        cv = StratifiedKFold(
            n_splits=EXPERIMENT.cv_folds,
            shuffle=True,
            random_state=SEEDS.cv_seed + r,
        )
        per_repeat.append(cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc"))
    return np.asarray(per_repeat)


def friedman_nemenyi(repeat_scores: dict) -> dict:
    """
    Friedman test with Nemenyi post-hoc over repeated-CV block means.

    Experimental unit = the per-repeat mean CV AUC (one value per repeat per
    model). Ordinary folds from a single CV split are NOT treated as
    independent datasets.
    """
    model_names = list(repeat_scores.keys())
    if len(model_names) < 3:
        raise ValueError("Friedman test requires at least 3 models.")
    # Each entry has shape (n_repeats, n_splits); average over folds within a
    # repeat -> one unit per repeat. Result shape: (n_units, n_models).
    block_means = np.column_stack(
        [np.atleast_2d(np.asarray(repeat_scores[m], dtype=float)).mean(axis=1)
         for m in model_names]
    )
    # Friedman ranks: rank models WITHIN each block (1 = highest AUC), then average.
    within_block_ranks = np.vstack(
        [stats.rankdata(-row, method="average") for row in block_means]
    )
    mean_ranks = within_block_ranks.mean(axis=0)
    unit_labels = [f"repeat_{i + 1}" for i in range(block_means.shape[0])]

    fried = cast(Any, stats.friedmanchisquare(
        *[np.asarray(block_means[:, j]) for j in range(block_means.shape[1])]
    ))
    stat = _as_float(fried[0])
    p = _as_float(fried[1])
    out = {
        "test": "Friedman (repeated-CV block means) + Nemenyi",
        "statistical_unit": "mean CV ROC-AUC of one repeated-CV block (1 unit per repeat)",
        "n_units": int(block_means.shape[0]),
        "n_models": len(model_names),
        "unit_labels": "|".join(unit_labels),
        "statistic": float(stat),
        "p_value": float(p),
        "average_ranks": {m: float(r) for m, r in zip(model_names, mean_ranks)},
        "rank_convention": "1 = best (highest ROC-AUC), averaged over blocks",
    }

    if np.isfinite(p) and p < 0.05:
        import scikit_posthocs as sp

        df = pd.DataFrame(block_means, columns=model_names, index=unit_labels)
        nemenyi = sp.posthoc_nemenyi_friedman(df.values)
        nemenyi.index = model_names
        nemenyi.columns = model_names
        out["nemenyi_pvalues"] = {
            f"{a}|{b}": _as_float(nemenyi.loc[a, b])
            for a in model_names
            for b in model_names
        }
        out["nemenyi_applied"] = True
    else:
        out["nemenyi_pvalues"] = None
        out["nemenyi_applied"] = False
        out["nemenyi_note"] = (
            "Nemenyi post-hoc NOT applied: the omnibus Friedman test was not "
            "significant at alpha=0.05."
        )
    return out


# ---------------------------------------------------------------------------
# Confusion matrix / curve data helpers
# ---------------------------------------------------------------------------
def confusion_matrix_frame(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def roc_curve_frame(y_true, y_proba) -> pd.DataFrame:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr})


def pr_curve_frame(y_true, y_proba) -> pd.DataFrame:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return pd.DataFrame({"recall": recall, "precision": precision})
