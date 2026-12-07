#!/usr/bin/env python
"""
Regenerate every publication figure from the corrected results files.

    python scripts/generate_figures.py

No model is retrained here: each figure is built from the CSV files written by
scripts/run_experiments.py, so the figures and the reported numbers cannot drift
apart. Every filename carries the dataset and (where relevant) the model.
"""

from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT
from src.preprocessing import ACTIVE_CONFIGS, out_dir

RESULTS = "results"
FIGS = "figures"
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def _read(path) -> pd.DataFrame:
    """Read a CSV that exists; raises FileNotFoundError when absent."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _read_opt(path) -> pd.DataFrame:
    """Read a CSV, returning an empty DataFrame when the file is absent."""
    try:
        return _read(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 1. Model metric comparison
# ---------------------------------------------------------------------------
def fig_model_metrics(df: pd.DataFrame, dataset: str):
    metrics = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(df))
    w = 0.11
    for i, m in enumerate(metrics):
        axes[0].bar(x + i * w, df[m], w, label=m.replace("_", " ").upper())
    axes[0].set_xticks(x + 3 * w)
    axes[0].set_xticklabels(df["model"], rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Classification metrics by model ({dataset})")
    axes[0].legend(ncol=4, fontsize=8, loc="lower right")

    brier = df["brier"]
    axes[1].bar(x, brier, color=COLORS[0])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["model"], rotation=15, ha="right")
    axes[1].set_ylabel("Brier score (lower is better)")
    axes[1].set_title(f"Brier score by model ({dataset})")
    for i, v in enumerate(brier):
        axes[1].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    _save(fig, os.path.join(out_dir_name(dataset), f"fig_model_metrics_{dataset}.png"))


def out_dir_name(dataset):
    d = os.path.join(FIGS, dataset)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 2 & 3. ROC and PR curves (from saved curve data)
# ---------------------------------------------------------------------------
def fig_curves(dataset: str):
    curve_dir = os.path.join(RESULTS, dataset, "curve_data")
    if not os.path.isdir(curve_dir):
        return
    metrics_df = _read_opt(os.path.join(RESULTS, "test_metrics.csv"))
    if metrics_df.empty:
        return
    sub = metrics_df[metrics_df["dataset"] == dataset]
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    for _, row in sub.iterrows():
        tag = str(row["model"]).replace(" ", "_")
        f = os.path.join(curve_dir, f"roc_{dataset}_{tag}.csv")
        d = _read_opt(f)
        if d.empty:
            continue
        ax.plot(d["fpr"], d["tpr"], label=f"{row['model']} (AUC={row['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC curves — holdout test ({dataset})")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, os.path.join(out_dir_name(dataset), f"fig_roc_curves_{dataset}.png"))

    fig, ax = plt.subplots(figsize=(7, 6))
    for _, row in sub.iterrows():
        tag = str(row["model"]).replace(" ", "_")
        f = os.path.join(curve_dir, f"pr_{dataset}_{tag}.csv")
        d = _read_opt(f)
        if d.empty:
            continue
        ax.plot(d["recall"], d["precision"], label=f"{row['model']} (PR-AUC={row['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision–Recall curves — holdout test ({dataset})")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, os.path.join(out_dir_name(dataset), f"fig_pr_curves_{dataset}.png"))


# ---------------------------------------------------------------------------
# 4. Confusion matrices
# ---------------------------------------------------------------------------
def fig_confusion(dataset: str):
    sub = _read_opt(os.path.join(RESULTS, "test_metrics.csv"))
    if sub.empty:
        return
    sub = sub[sub["dataset"] == dataset]
    curve_dir = os.path.join(RESULTS, dataset, "curve_data")
    n = len(sub)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, sub.iterrows()):
        tag = str(row["model"]).replace(" ", "_")
        f = os.path.join(curve_dir, f"confusion_{dataset}_{tag}.csv")
        cm_row = _read_opt(f)
        if cm_row.empty:
            ax.axis("off")
            continue
        d = cm_row.iloc[0]
        cm = np.array(
            [[d["true_negative"], d["false_positive"]], [d["false_negative"], d["true_positive"]]]
        )
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in zip([(0, 0), (0, 1), (1, 0), (1, 1)], cm.ravel()):
            ax.text(j, i, int(v), ha="center", va="center", color="black", fontsize=13)
        ax.set_xticks([0, 1], ["Stay", "Leave"])
        ax.set_yticks([0, 1], ["Stay", "Leave"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{row['model']}\nAcc={row['accuracy']:.3f}")
    fig.suptitle(f"Confusion matrices — holdout test ({dataset})")
    _save(fig, os.path.join(out_dir_name(dataset), f"fig_confusion_matrices_{dataset}.png"))


# ---------------------------------------------------------------------------
# 5. Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def fig_bootstrap_ci():
    ci = _read_opt(os.path.join(RESULTS, "bootstrap_confidence_intervals.csv"))
    if ci.empty:
        return
    for metric in ["roc_auc", "pr_auc", "f1", "accuracy", "brier"]:
        sub = ci[ci["metric"] == metric]
        if sub.empty:
            continue
        datasets = sub["dataset"].unique()
        fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            s = sub[sub["dataset"] == ds].reset_index(drop=True)
            y = np.arange(len(s))
            ax.errorbar(
                s["point_estimate"], y,
                xerr=[s["point_estimate"] - s["ci_lower"], s["ci_upper"] - s["point_estimate"]],
                fmt="o", capsize=4, color=COLORS[0],
            )
            ax.set_yticks(y)
            ax.set_yticklabels(s["model"], fontsize=8)
            ax.set_xlabel(f"{metric.replace('_', ' ').upper()} (95% percentile bootstrap CI, B=1000)")
            ax.set_title(ds)
        fig.suptitle(f"Bootstrap 95% confidence intervals — {metric.replace('_', ' ').upper()}")
        _save(fig, os.path.join(FIGS, f"fig_bootstrap_ci_{metric}.png"))


# ---------------------------------------------------------------------------
# 6. Calibration curves + ECE before/after
# ---------------------------------------------------------------------------
def fig_calibration():
    bins = _read_opt(os.path.join(RESULTS, "calibration_curves_data.csv"))
    calib = _read_opt(os.path.join(RESULTS, "calibration_metrics.csv"))
    if bins.empty or calib.empty:
        return
    for ds in bins["dataset"].unique():
        b = bins[(bins["dataset"] == ds) & (bins["n"] > 0)]
        if b.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly calibrated")
        for model in b["model"].unique():
            for stage, style in (("before_calibration", "--"), ("after_calibration", "-")):
                s = b[(b["model"] == model) & (b["stage"] == stage)].sort_values("bin_lower")
                if s.empty:
                    continue
                ax.plot(
                    s["mean_predicted_probability"], s["observed_frequency"],
                    style, marker="o", markersize=4,
                    label=f"{model} ({stage.replace('_', ' ')})",
                )
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title(f"Calibration curves (10 equal-width bins) — {ds}")
        ax.legend(fontsize=7, loc="upper left")
        _save(fig, os.path.join(out_dir_name(ds), f"fig_calibration_curves_{ds}.png"))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels, before, after = [], [], []
    for _, r in calib.iterrows():
        labels.append(f"{r['dataset']}\n{r['model'].replace(' ', '_')}")
        before.append(r["ece_before"])
        after.append(r["ece_after"])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, before, 0.4, label="Before calibration", color=COLORS[1])
    ax.bar(x + 0.2, after, 0.4, label="After isotonic calibration", color=COLORS[2])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Expected Calibration Error (10 equal-width bins)")
    ax.set_title("ECE before vs after leakage-free isotonic calibration")
    ax.legend()
    _save(fig, os.path.join(FIGS, "fig_ece_before_after.png"))


# ---------------------------------------------------------------------------
# 7. SHAP global importance
# ---------------------------------------------------------------------------
def fig_shap():
    shap_df = _read_opt(os.path.join(RESULTS, "shap_global_importance.csv"))
    if shap_df.empty:
        return
    for (ds, model), g in shap_df.groupby(["dataset", "model"]):
        g = g.sort_values("mean_abs_shap", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(g["feature_name"], g["mean_abs_shap"], color=COLORS[0])
        ax.set_xlabel("mean |SHAP value|")
        ax.set_title(f"SHAP global importance — {model} ({ds})")
        tag = str(model).replace(" ", "_")
        _save(fig, os.path.join(out_dir_name(ds), f"fig_shap_importance_{ds}_{tag}.png"))


# ---------------------------------------------------------------------------
# 8. Explanation stability
# ---------------------------------------------------------------------------
def fig_stability():
    st = _read_opt(os.path.join(RESULTS, "explanation_stability.csv"))
    if st.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{r['dataset']}\n{r['model']}" for _, r in st.iterrows()]
    x = np.arange(len(st))
    means = st["mean_jaccard"].to_numpy(dtype=float)
    lowers = st["ci_lower"].to_numpy(dtype=float)
    uppers = st["ci_upper"].to_numpy(dtype=float)
    err = np.vstack([np.maximum(means - lowers, 0.0), np.maximum(uppers - means, 0.0)])
    ax.bar(x, means, color=COLORS[0], yerr=err, capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Jaccard similarity")
    ax.set_title(
        f"Explanation stability — top-{int(st['top_k'].iloc[0])} SHAP sets, "
        f"{int(st['n_bootstrap'].iloc[0])} bootstrap resamples (95% CI)"
    )
    _save(fig, os.path.join(FIGS, "fig_explanation_stability.png"))


# ---------------------------------------------------------------------------
# 9. SHAP-LIME consistency
# ---------------------------------------------------------------------------
def fig_shap_lime():
    inst_dir_files = []
    for cfg in ACTIVE_CONFIGS:
        p = os.path.join(RESULTS, cfg.name, "shap_lime_consistency_instances.csv")
        if os.path.exists(p):
            inst_dir_files.append((cfg.name, p))
    if not inst_dir_files:
        return
    fig, axes = plt.subplots(1, len(inst_dir_files), figsize=(6.5 * len(inst_dir_files), 4.5), squeeze=False)
    for ax, (ds, p) in zip(axes[0], inst_dir_files):
        d = _read_opt(p)
        if d.empty:
            continue
        ax.bar(np.arange(len(d)), d["jaccard_similarity"].to_numpy(dtype=float), color=COLORS[3])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Test instance")
        ax.set_ylabel("Per-instance Jaccard (top-5 SHAP vs top-5 LIME)")
        ax.set_title(
            f"SHAP–LIME consistency — {ds}\n"
            f"mean={d['jaccard_similarity'].mean():.3f}, n={len(d)}"
        )
    _save(fig, os.path.join(FIGS, "fig_shap_lime_consistency.png"))


# ---------------------------------------------------------------------------
# 10 & 11. Fairness (gender and age) + permutation tests
# ---------------------------------------------------------------------------
def fig_fairness():
    fair = _read_opt(os.path.join(RESULTS, "fairness_metrics.csv"))
    perm = _read_opt(os.path.join(RESULTS, "fairness_permutation_tests.csv"))
    if fair.empty:
        return
    for attr, fname in (("Gender", "gender"), ("Age_Group", "age")):
        sub = fair[fair["protected_attribute"] == attr]
        if sub.empty:
            continue
        datasets = sub["dataset"].unique()
        fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 4.5), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            s = sub[sub["dataset"] == ds]
            labels = s["subgroup"].tolist()
            x = np.arange(len(s))
            ax.bar(x - 0.2, s["positive_prediction_rate"], 0.4, label="Selection rate", color=COLORS[0])
            ax.bar(x + 0.2, s["tpr"], 0.4, label="TPR", color=COLORS[2])
            ax.bar(x + 0.4, s["fpr"], 0.2, label="FPR", color=COLORS[3])
            ax.set_xticks(x + 0.1)
            ax.set_xticklabels(labels, rotation=20)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Rate")
            dpd = s["dpd"].iloc[0]
            eo = s["eo_difference"].iloc[0]
            eod = s["equalized_odds_disparity"].iloc[0]
            ax.set_title(f"{ds}: DPD={dpd:.3f}, EO-diff={eo:.3f}, EO-disparity={eod:.3f}")
            ax.legend(fontsize=8)
        fig.suptitle(f"Fairness by {attr} (best-AUC model per dataset)")
        _save(fig, os.path.join(FIGS, f"fig_fairness_{fname}.png"))

        # per-dataset copies
        for ds in datasets:
            s = sub[sub["dataset"] == ds]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            x = np.arange(len(s))
            ax.bar(x - 0.2, s["positive_prediction_rate"], 0.4, label="Selection rate", color=COLORS[0])
            ax.bar(x + 0.2, s["tpr"], 0.4, label="TPR", color=COLORS[2])
            ax.bar(x + 0.4, s["fpr"], 0.2, label="FPR", color=COLORS[3])
            ax.set_xticks(x + 0.1)
            ax.set_xticklabels(s["subgroup"], rotation=20)
            ax.set_ylabel("Rate")
            ax.set_title(f"Fairness by {attr} — {ds}")
            ax.legend(fontsize=8)
            _save(fig, os.path.join(out_dir_name(ds), f"fig_fairness_{fname}_{ds}.png"))

    if perm.empty:
        return
    fig, axes = plt.subplots(1, len(perm), figsize=(5.5 * len(perm), 4), squeeze=False)
    for ax, (_, r) in zip(axes[0], perm.iterrows()):
        ax.bar([r["observed_dpd"]], [1], color=COLORS[3], label=f"Observed |DPD| = {r['observed_abs_dpd']:.3f}")
        ax.bar([r["null_dpd_mean"]], [1], color="lightgray", label=f"Null mean = {r['null_dpd_mean']:.3f}")
        ax.set_xlabel("Demographic parity difference")
        ax.set_yticks([])
        ax.set_title(
            f"{r['dataset']} / {r['sensitive_attribute']}\np={r['p_value']:.4f}, B={r['n_permutations']}"
        )
        ax.legend(fontsize=7)
    fig.suptitle("Fairness permutation tests (H0: predictions independent of protected attribute)")
    _save(fig, os.path.join(FIGS, "fig_fairness_permutation_tests.png"))


def main():
    os.chdir(ROOT)
    metrics = _read_opt(os.path.join(RESULTS, "test_metrics.csv"))
    if metrics.empty:
        print("results/test_metrics.csv not found - run scripts/run_experiments.py first.")
        return
    for ds in metrics["dataset"].unique():
        sub = metrics[metrics["dataset"] == ds]
        fig_model_metrics(sub, ds)
        fig_curves(ds)
        fig_confusion(ds)
    fig_bootstrap_ci()
    fig_calibration()
    fig_shap()
    fig_stability()
    fig_shap_lime()
    fig_fairness()
    print("All figures regenerated from results/.")


if __name__ == "__main__":
    main()
