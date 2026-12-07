#!/usr/bin/env python
"""
Standalone XAI runner: SHAP / LIME / fidelity / stability for one dataset.

    python scripts/run_xai.py --dataset ibm
    python scripts/run_xai.py --dataset saudi --model "Random Forest"

Corrected design:
  * current `src.preprocessing.load_and_clean` API (5 return values);
  * model selection by REPEATED CROSS-VALIDATION on TRAINING data only -- the
    holdout test set is never used to decide which model gets explained;
  * feature names from `transformed_feature_names`, wrapped in a
    `FeatureNameMapper` so SHAP and LIME share one canonical feature namespace;
  * LIME configured explicitly (num_samples=5000, random_state=42,
    discretize_continuous=False so LIME keys are exactly feature names);
  * CSV output only; figures are produced from these CSVs elsewhere.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import EXPERIMENT, SEEDS
from src.evaluation import repeated_cv_scores
from src.explainability import (
    FeatureNameMapper,
    explain_and_check_stability,
    explanation_fidelity,
    shap_lime_consistency,
)
from src.models import MODEL_SPECS
from src.preprocessing import (
    ACTIVE_CONFIGS,
    build_preprocessor,
    load_and_clean,
    predictor_columns,
    results_dir,
    transformed_feature_names,
)
from src.tuning import tune_model
from src.validation import check_dataset, check_xai

CONFIGS = {c.name: c for c in ACTIVE_CONFIGS}


def main():
    parser = argparse.ArgumentParser(description="HULAAN XAI runner")
    parser.add_argument(
        "--dataset",
        choices=list(CONFIGS.keys()),
        default="ibm",
        help="Which dataset config to use",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name (default: selected by mean repeated-CV ROC-AUC on the "
            "TRAINING data; the test set is not used for selection)"
        ),
    )
    args = parser.parse_args()

    os.chdir(_ROOT)
    np.random.seed(SEEDS.primary_seed)
    cfg = CONFIGS[args.dataset]

    if not os.path.exists(cfg.path):
        print(f"Dataset not found: {cfg.path}")
        sys.exit(1)

    X, y, cat_cols, num_cols, audit = load_and_clean(cfg)
    model_cat_cols, model_num_cols = predictor_columns(cat_cols, num_cols)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=EXPERIMENT.test_size,
        stratify=y,
        random_state=SEEDS.split_seed,
    )
    print(
        f"[{cfg.name}] Split: train={len(X_train)}, test={len(X_test)} "
        f"(stratified {EXPERIMENT.test_size:.0%}, random_state={SEEDS.split_seed})"
    )
    for chk in check_dataset(cfg, audit):
        print(f"  [{'PASS' if chk['passed'] else 'FAIL'}] {chk['check']}: {chk['detail']}")

    # Fit all models (or the requested one) and pick best by AUC if not specified
    fitted = {}
    for name, spec in MODEL_SPECS.items():
        if args.model and name != args.model:
            continue
        pre = build_preprocessor(
            model_cat_cols, model_num_cols, scale_numeric=spec["needs_scaling"]
        )
        fitted[name] = tune_model(name, spec, pre, X_train, y_train)

    if not fitted:
        print(f"No model matched --model={args.model}")
        sys.exit(1)

    from sklearn.metrics import roc_auc_score

    if args.model:
        best_name = args.model
        selection = "explicitly supplied via --model"
    else:
        cv_table = {
            n: float(np.mean(repeated_cv_scores(m, X_train, y_train)))
            for n, m in fitted.items()
        }
        best_name = max(cv_table, key=cv_table.get)
        selection = "highest mean repeated-CV ROC-AUC on the TRAINING data"
        print("[CV] mean training CV ROC-AUC:", {k: round(v, 4) for k, v in cv_table.items()})

    best_model = fitted[best_name]
    test_auc = float(roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1]))
    print(f"\nUsing model: {best_name} (selection: {selection})")
    print(f"Holdout test ROC-AUC = {test_auc:.4f}  [reported only; not used for selection]")

    # ---- canonical feature namespace --------------------------------
    prep = best_model.named_steps["prep"]
    feature_names = transformed_feature_names(prep, model_cat_cols, model_num_cols)
    mapper = FeatureNameMapper(feature_names)
    print(f"[{cfg.name}] Transformed features: {len(feature_names)}")

    # ---- explain -----------------------------------------------------
    shap_values, stability_summary, stability_resamples, _ = explain_and_check_stability(
        cfg, best_model, X_train, X_test, mapper
    )
    consistency_mean, consistency_df = shap_lime_consistency(
        cfg, best_model, X_train, X_test, mapper
    )
    fidelity = explanation_fidelity(cfg, best_model, X_train, X_test)

    for chk in check_xai(cfg, mapper, shap_values, consistency_df):
        print(f"  [{'PASS' if chk['passed'] else 'FAIL'}] {chk['check']}: {chk['detail']}")

    # ---- persist CSV results ----------------------------------------
    out = results_dir(cfg)
    os.makedirs(out, exist_ok=True)
    tag = best_name.replace(" ", "_")

    (
        pd.DataFrame(
            {
                "feature_index": range(len(feature_names)),
                "feature_name": feature_names,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .assign(dataset=cfg.name, model=best_name)
        .to_csv(os.path.join(out, f"shap_global_{cfg.name}_{tag}.csv"), index=False)
    )

    local_rows = []
    for i in range(shap_values.shape[0]):
        top = np.argsort(np.abs(shap_values[i]))[::-1][:10]
        for rank, j in enumerate(top, start=1):
            local_rows.append(
                {
                    "dataset": cfg.name,
                    "model": best_name,
                    "test_row": int(i),
                    "rank": rank,
                    "feature_index": int(j),
                    "feature_name": feature_names[j],
                    "shap_value": float(shap_values[i, j]),
                }
            )
    pd.DataFrame(local_rows).to_csv(
        os.path.join(out, f"shap_local_{cfg.name}_{tag}.csv"), index=False
    )

    mapper.to_frame().to_csv(os.path.join(out, "feature_name_mapping.csv"), index=False)
    stability_resamples.to_csv(
        os.path.join(out, "explanation_stability_resamples.csv"), index=False
    )
    pd.DataFrame([stability_summary]).assign(dataset=cfg.name, model=best_name).to_csv(
        os.path.join(out, "explanation_stability.csv"), index=False
    )
    consistency_df.to_csv(
        os.path.join(out, "shap_lime_consistency_instances.csv"), index=False
    )

    print(
        f"\nMean Jaccard stability : "
        f"{float(stability_summary.get('mean_jaccard', float('nan'))):.4f}"
    )
    print(f"SHAP-LIME consistency  : {consistency_mean:.4f} over {len(consistency_df)} instances")
    print(f"Surrogate fidelity     : {fidelity:.2%}")
    print(f"Results written to     : {out}")
    print("Done.")


if __name__ == "__main__":
    main()
