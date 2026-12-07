"""
Fairness auditing over multiple sensitive attributes (Gender, Age_Group, …).
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
)
from sklearn.metrics import accuracy_score

from .models import RANDOM_SEED
from .preprocessing import out_dir, results_dir


def fairness_check(cfg, name, model, X_test, y_test, sensitive_col):
    y_pred = model.predict(X_test)
    sensitive_features = X_test[sensitive_col]

    dpd = demographic_parity_difference(
        y_test, y_pred, sensitive_features=sensitive_features
    )
    eod = equalized_odds_difference(
        y_test, y_pred, sensitive_features=sensitive_features
    )

    mf = MetricFrame(
        metrics={"selection_rate": selection_rate, "accuracy": accuracy_score},
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    by_group = mf.by_group
    if by_group is None or by_group.empty:
        # A sensitive column made only of NaN/None yields no groups at all;
        # MetricFrame reports the gap metrics but has nothing to break down.
        print(f"\n[{cfg.name}] [Fairness] {name} by {sensitive_col}:")
        print(f"    WARNING: no usable groups in '{sensitive_col}' — skipping breakdown.")
        print(f"    DPD: {dpd:.4f}  EOD: {eod:.4f}")
        return dpd, eod

    print(f"\n[{cfg.name}] [Fairness] {name} by {sensitive_col}:")
    print(by_group.round(4))
    print(f"    DPD: {dpd:.4f}  EOD: {eod:.4f}")

    if "selection_rate" not in by_group.columns:
        print(
            f"    WARNING: 'selection_rate' unavailable for '{sensitive_col}' — "
            "skipping fairness figure."
        )
        return dpd, eod

    ax = by_group["selection_rate"].plot(kind="bar", figsize=(5, 4), color="#4C72B0")
    ax.set_ylabel("Predicted attrition rate")
    ax.set_title(
        f"Predicted Attrition Rate by {sensitive_col} — {name} ({cfg.name})"
    )
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_fairness_{sensitive_col}_{name.replace(' ', '_')}.png",
        dpi=200,
    )
    plt.close()
    return dpd, eod


def fairness_permutation_test(
    cfg, model, X_test, y_test, sensitive_col, n_permutations: int = 1000
):
    y_pred = model.predict(X_test)
    sensitive = X_test[sensitive_col].values
    observed_dpd = demographic_parity_difference(
        y_test, y_pred, sensitive_features=sensitive
    )

    rng = np.random.RandomState(RANDOM_SEED)
    null_dpds = np.array(
        [
            demographic_parity_difference(
                y_test, y_pred, sensitive_features=rng.permutation(sensitive)
            )
            for _ in range(n_permutations)
        ]
    )
    p_value = (np.sum(np.abs(null_dpds) >= np.abs(observed_dpd)) + 1) / (
        n_permutations + 1
    )

    print(
        f"\n[{cfg.name}] [Fairness significance] {sensitive_col}: "
        f"DPD = {observed_dpd:.4f}; permutation p = {p_value:.4f}"
    )

    plt.figure(figsize=(6, 4))
    plt.hist(null_dpds, bins=30, color="lightgray", label="Null distribution")
    plt.axvline(
        observed_dpd, color="red", linewidth=2, label=f"Observed ({observed_dpd:.3f})"
    )
    plt.xlabel("Demographic parity difference")
    plt.title(f"Fairness Permutation Test — {sensitive_col} ({cfg.name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_fairness_permutation_{sensitive_col}.png", dpi=200
    )
    plt.close()
    return observed_dpd, p_value


def fairness_threshold_tradeoff(
    cfg,
    model,
    X_test,
    y_test,
    sensitive_col,
    thresholds=None,
):
    if thresholds is None:
        thresholds = np.arange(0.2, 0.81, 0.05)
    y_proba = model.predict_proba(X_test)[:, 1]
    sensitive = X_test[sensitive_col]
    dpds, eods, accs = [], [], []
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        dpds.append(
            demographic_parity_difference(
                y_test, y_pred_t, sensitive_features=sensitive
            )
        )
        eods.append(
            equalized_odds_difference(
                y_test, y_pred_t, sensitive_features=sensitive
            )
        )
        accs.append(accuracy_score(y_test, y_pred_t))

    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, dpds, marker="o", label="Demographic parity difference")
    plt.plot(thresholds, eods, marker="s", label="Equalized odds difference")
    plt.plot(thresholds, accs, marker="^", linestyle="--", label="Accuracy")
    plt.xlabel("Decision threshold")
    plt.title(f"Fairness–Accuracy Trade-off ({sensitive_col}, {cfg.name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_fairness_threshold_tradeoff_{sensitive_col}.png", dpi=200
    )
    plt.close()
    return pd.DataFrame(
        {"threshold": thresholds, "dpd": dpds, "eod": eods, "accuracy": accs}
    )


def run_fairness_suite(cfg, best_name, best_model, X_test, y_test) -> dict:
    """Full fairness suite over every sensitive column in cfg.sensitive_cols."""
    fairness_results = {}
    rows = []
    for col in cfg.sensitive_cols:
        if col not in X_test.columns:
            print(f"\n[{cfg.name}] [Fairness] '{col}' not found in test data — skipping.")
            continue
        dpd, eod = fairness_check(cfg, best_name, best_model, X_test, y_test, col)
        _, p_value = fairness_permutation_test(
            cfg, best_model, X_test, y_test, col
        )
        fairness_threshold_tradeoff(cfg, best_model, X_test, y_test, col)
        fairness_results[col] = {
            "dpd": dpd,
            "eod": eod,
            "permutation_p": p_value,
        }
        rows.append(
            {
                "sensitive_col": col,
                "dpd": dpd,
                "eod": eod,
                "permutation_p": p_value,
            }
        )

    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(results_dir(cfg), "fairness.csv"), index=False
        )
    return fairness_results
