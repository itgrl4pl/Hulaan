"""
Predictive metrics, bootstrap CIs, calibration (ECE), statistical tests,
SMOTE ablation, and HULAAN Table 1b rubric scoring.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from statsmodels.stats.contingency_tables import mcnemar

from .models import RANDOM_SEED
from .preprocessing import build_preprocessor, out_dir, results_dir


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def evaluate(name, model, X_test, y_test, results: dict):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_test, y_proba),
        "Brier": brier_score_loss(y_test, y_proba),
    }
    return y_proba


def expected_calibration_error(y_test, y_proba, n_bins: int = 10) -> float:
    y_test = np.array(y_test)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_proba >= bins[i]) & (
            y_proba < bins[i + 1] if i < n_bins - 1 else y_proba <= bins[i + 1]
        )
        if mask.sum() == 0:
            continue
        acc_in_bin = y_test[mask].mean()
        conf_in_bin = y_proba[mask].mean()
        ece += (mask.sum() / len(y_test)) * abs(acc_in_bin - conf_in_bin)
    return ece


def apply_posthoc_calibration(
    name, model, X_train, y_train, X_test, y_test, method: str = "isotonic"
):
    """Platt / isotonic recalibration; reports ECE & Brier before/after."""
    y_proba_before = model.predict_proba(X_test)[:, 1]
    ece_before = expected_calibration_error(y_test, y_proba_before)
    brier_before = brier_score_loss(y_test, y_proba_before)

    calibrated = CalibratedClassifierCV(model, method=method, cv=5)
    calibrated.fit(X_train, y_train)
    y_proba_after = calibrated.predict_proba(X_test)[:, 1]
    ece_after = expected_calibration_error(y_test, y_proba_after)
    brier_after = brier_score_loss(y_test, y_proba_after)

    print(f"\n[Post-hoc calibration] {name} ({method}):")
    print(f"    ECE:   {ece_before:.4f} -> {ece_after:.4f}")
    print(f"    Brier: {brier_before:.4f} -> {brier_after:.4f}")
    print(
        "    (Recalibration should not change ranking/AUC-ROC materially — "
        "it only rescales predicted probabilities to better match observed "
        "frequencies.)"
    )
    return calibrated, {
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
    }


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_ci(model, X_test, y_test, metric_fn, n_boot: int = 1000, alpha: float = 0.05):
    rng = np.random.RandomState(RANDOM_SEED)
    y_proba_full = model.predict_proba(X_test)[:, 1]
    y_pred_full = model.predict(X_test)
    n = len(y_test)
    scores = []
    y_test_arr = np.array(y_test)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            if metric_fn is roc_auc_score:
                scores.append(metric_fn(y_test_arr[idx], y_proba_full[idx]))
            else:
                scores.append(metric_fn(y_test_arr[idx], y_pred_full[idx]))
        except ValueError:
            continue
    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return np.mean(scores), lo, hi


def report_bootstrap_cis(cfg, fitted_models, X_test, y_test):
    print(f"\n[{cfg.name}] [4.1 Bootstrap 95% CIs] (1000 resamples)")
    rows = []
    for name, model in fitted_models.items():
        acc_mean, acc_lo, acc_hi = bootstrap_ci(model, X_test, y_test, accuracy_score)
        auc_mean, auc_lo, auc_hi = bootstrap_ci(model, X_test, y_test, roc_auc_score)
        print(
            f"    {name}: Accuracy={acc_mean:.4f} [{acc_lo:.4f}, {acc_hi:.4f}]  "
            f"AUC-ROC={auc_mean:.4f} [{auc_lo:.4f}, {auc_hi:.4f}]"
        )
        rows.append(
            {
                "Model": name,
                "Accuracy_mean": acc_mean,
                "Accuracy_lo": acc_lo,
                "Accuracy_hi": acc_hi,
                "AUC_mean": auc_mean,
                "AUC_lo": auc_lo,
                "AUC_hi": auc_hi,
            }
        )
    ci_df = pd.DataFrame(rows).set_index("Model")
    ci_df.to_csv(os.path.join(results_dir(cfg), "confidence_intervals.csv"))

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        ci_df["AUC_mean"],
        ci_df.index,
        xerr=[ci_df["AUC_mean"] - ci_df["AUC_lo"], ci_df["AUC_hi"] - ci_df["AUC_mean"]],
        fmt="o",
        capsize=4,
    )
    plt.xlabel("AUC-ROC (95% bootstrap CI)")
    plt.title(f"Model AUC-ROC with Bootstrap CIs ({cfg.name})")
    plt.tight_layout()
    plt.savefig(f"{out_dir(cfg)}/fig_bootstrap_ci_auc.png", dpi=200)
    plt.close()
    return ci_df


def report_ece(cfg, fitted_models, X_test, y_test):
    print(f"\n[{cfg.name}] [3.7/4.2 Expected Calibration Error]")
    ece_scores = {}
    rows = []
    for name, model in fitted_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        ece = expected_calibration_error(y_test, y_proba)
        ece_scores[name] = ece
        brier = brier_score_loss(y_test, y_proba)
        rows.append({"Model": name, "ECE": ece, "Brier": brier})
        print(f"    {name}: ECE = {ece:.4f}")

    pd.DataFrame(rows).to_csv(
        os.path.join(results_dir(cfg), "calibration.csv"), index=False
    )

    plt.figure(figsize=(7, 4))
    plt.bar(ece_scores.keys(), ece_scores.values(), color="#55A868")
    plt.ylabel("Expected Calibration Error")
    plt.title(f"Calibration Error by Model ({cfg.name})")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(f"{out_dir(cfg)}/fig_ece_comparison.png", dpi=200)
    plt.close()
    return ece_scores


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def mcnemar_test(cfg, name_a, y_pred_a, name_b, y_pred_b, y_test):
    correct_a = np.array(y_pred_a) == np.array(y_test)
    correct_b = np.array(y_pred_b) == np.array(y_test)
    n01 = np.sum(correct_a & ~correct_b)
    n10 = np.sum(~correct_a & correct_b)
    table = [
        [np.sum(correct_a & correct_b), n01],
        [n10, np.sum(~correct_a & ~correct_b)],
    ]
    result = mcnemar(table, exact=(n01 + n10 < 25), correction=True)
    print(
        f"\n[{cfg.name}] [4.4 McNemar] {name_a} vs {name_b}: "
        f"statistic={result.statistic:.3f}, p={result.pvalue:.4f}"
    )
    return result.statistic, result.pvalue


def diagnose_mcnemar_disagreement(cfg, name_a, y_pred_a, name_b, y_pred_b, y_test, X_test):
    """Profile cases where the two models disagree (Sec 5.5)."""
    y_pred_a = np.array(y_pred_a)
    y_pred_b = np.array(y_pred_b)
    y_test = np.array(y_test)
    disagree_mask = y_pred_a != y_pred_b
    print(
        f"\n[{cfg.name}] [Diagnostic] {name_a} vs {name_b} disagree on "
        f"{disagree_mask.sum()}/{len(disagree_mask)} test cases ({disagree_mask.mean():.1%})."
    )

    X_disagree = X_test[disagree_mask]
    X_agree = X_test[~disagree_mask]
    rows = []
    for col in X_test.columns:
        if pd.api.types.is_numeric_dtype(X_test[col]):
            rows.append(
                {
                    "feature": col,
                    "mean_disagree": X_disagree[col].mean(),
                    "mean_agree": X_agree[col].mean(),
                    "diff": X_disagree[col].mean() - X_agree[col].mean(),
                }
            )
    profile = pd.DataFrame(rows).sort_values("diff", key=abs, ascending=False)
    print(
        f"[{cfg.name}] [Diagnostic] Top features distinguishing disagreement cases "
        "(numeric, by |mean diff|):"
    )
    print(profile.head(10).round(3).to_string(index=False))
    profile.to_csv(
        os.path.join(results_dir(cfg), "mcnemar_disagreement_profile.csv"), index=False
    )
    return profile


def friedman_nemenyi(cfg, cv_scores_dict):
    model_names = list(cv_scores_dict.keys())
    score_matrix = np.array([cv_scores_dict[m] for m in model_names])

    stat, p = stats.friedmanchisquare(*score_matrix)
    print(
        f"\n[{cfg.name}] [4.4 Friedman] across {len(model_names)} models, "
        f"{score_matrix.shape[1]} folds: chi2={stat:.3f}, p={p:.4f}"
    )

    if p < 0.05:
        df_scores = pd.DataFrame(score_matrix.T, columns=model_names)
        nemenyi = sp.posthoc_nemenyi_friedman(df_scores.values)
        nemenyi.index = model_names
        nemenyi.columns = model_names
        print(nemenyi.round(4))

        plt.figure(figsize=(6, 5))
        sns.heatmap(nemenyi, annot=True, fmt=".3f", cmap="coolwarm_r", vmin=0, vmax=1)
        plt.title(f"Nemenyi Post-hoc p-values ({cfg.name})")
        plt.tight_layout()
        plt.savefig(f"{out_dir(cfg)}/fig_nemenyi_posthoc.png", dpi=200)
        plt.close()
        return stat, p, nemenyi
    print(
        "    Friedman test not significant — report honestly rather than "
        "cherry-picking a pairwise comparison."
    )
    return stat, p, None


def paired_significance(cfg, model_a_name, scores_a, model_b_name, scores_b):
    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
    try:
        w_stat, w_p = stats.wilcoxon(scores_a, scores_b)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    diff = np.array(scores_a) - np.array(scores_b)
    cohens_d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
    print(f"\n[{cfg.name}] [4.4] {model_a_name} vs {model_b_name} (5-fold CV AUC-ROC):")
    print(
        f"    Paired t-test: t={t_stat:.3f}, p={p_val:.4f} | "
        f"Wilcoxon: W={w_stat:.3f}, p={w_p:.4f} | Cohen's d={cohens_d:.3f}"
    )
    return t_stat, p_val, w_stat, w_p, cohens_d


# ---------------------------------------------------------------------------
# SMOTE ablation
# ---------------------------------------------------------------------------
def smote_ablation(cfg, name, spec, cat_cols, num_cols, X_train, y_train, X_test, y_test):
    results = {}
    for use_smote in [True, False]:
        steps = [("prep", build_preprocessor(cat_cols, num_cols, spec["needs_scaling"]))]
        if use_smote:
            steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
        steps.append(("clf", spec["estimator"]))
        pipe = ImbPipeline(steps=steps) if use_smote else Pipeline(steps=steps)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        label = "With SMOTE" if use_smote else "Without SMOTE"
        results[label] = {
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
        }
    ablation_df = pd.DataFrame(results).T
    print(f"\n[{cfg.name}] [3.2 Ablation] {name} — SMOTE effect on minority class:")
    print(ablation_df.round(4))
    ablation_df.to_csv(
        os.path.join(results_dir(cfg), f"smote_ablation_{name.replace(' ', '_')}.csv")
    )

    ablation_df.plot(kind="bar", figsize=(7, 5), rot=0)
    plt.ylabel("Score")
    plt.title(f"SMOTE Ablation — {name} ({cfg.name})")
    plt.tight_layout()
    plt.savefig(f"{out_dir(cfg)}/fig_smote_ablation_{name.replace(' ', '_')}.png", dpi=200)
    plt.close()
    return ablation_df


# ---------------------------------------------------------------------------
# HULAAN Table 1b rubric
# ---------------------------------------------------------------------------
def band(value, thresholds, higher_is_better: bool):
    e, g, f = thresholds
    if higher_is_better:
        if value >= e:
            return "Excellent"
        if value >= g:
            return "Good"
        if value >= f:
            return "Fair"
        return "Poor"
    else:
        if value < e:
            return "Excellent"
        if value < g:
            return "Good"
        if value < f:
            return "Fair"
        return "Poor"


def score_hulaan_rubric(
    cfg,
    model_name,
    auc_roc,
    brier,
    dpd,
    stability_overlap,
    shap_lime_agreement,
):
    """Implements manuscript Table 1b thresholds automatically."""
    scores = {
        "Predictive Performance (AUC-ROC)": band(
            auc_roc, [0.85, 0.75, 0.65], higher_is_better=True
        ),
        "Calibration (Brier Score)": band(
            brier, [0.10, 0.15, 0.20], higher_is_better=False
        ),
        "Fairness (Demographic Parity Diff.)": band(
            dpd, [0.05, 0.10, 0.15], higher_is_better=False
        ),
        "Explanation Stability (bootstrap overlap)": band(
            stability_overlap, [0.90, 0.75, 0.50], higher_is_better=True
        ),
        "Explainability (SHAP/LIME consistency)": band(
            shap_lime_agreement, [0.70, 0.50, 0.30], higher_is_better=True
        ),
    }
    print(f"\n[{cfg.name}] [HULAAN Table 1b rubric] {model_name}:")
    for dim, s in scores.items():
        print(f"    {dim}: {s}")
    return scores


# ---------------------------------------------------------------------------
# Plot helpers used by the main pipeline
# ---------------------------------------------------------------------------
def plot_metrics_bar(cfg, results_df):
    ax = results_df[["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]].plot(
        kind="bar", figsize=(9, 5), rot=20
    )
    ax.set_ylabel("Score")
    ax.set_title(f"Predictive Performance by Model ({cfg.name})")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out_dir(cfg)}/fig_metrics_comparison.png", dpi=200)
    plt.close()


def plot_roc_curves(cfg, fitted_models, X_test, y_test):
    plt.figure(figsize=(7, 6))
    for name, model in fitted_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves — All Models ({cfg.name})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out_dir(cfg)}/fig_roc_curves.png", dpi=200)
    plt.close()


def plot_confusion_matrix(cfg, name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Leave"],
        yticklabels=["Stay", "Leave"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {name} ({cfg.name})")
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_confusion_matrix_{name.replace(' ', '_')}.png", dpi=200
    )
    plt.close()


def plot_calibration_curve(cfg, name, model, X_test, y_test):
    y_proba = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
    plt.figure(figsize=(6, 6))
    plt.plot(prob_pred, prob_true, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(
        f"Calibration Curve — {name} "
        f"(Brier={brier_score_loss(y_test, y_proba):.4f}, {cfg.name})"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_calibration_{name.replace(' ', '_')}.png", dpi=200
    )
    plt.close()
