#!/usr/bin/env python
"""
HULAAN corrected experimental pipeline — main entry point.

Run from the project root (HULAAN/):

    python scripts/run_experiments.py

Design (all values are read from configs/, nothing is hard-coded):
  * stratified 85/15 holdout, seed 42
  * leakage-free imblearn Pipeline: preprocessing -> SMOTE -> classifier
  * isotonic calibration fitted on TRAINING folds only
  * SHAP (Tree/Linear explainer) + LIME (num_samples=5000, random_state=42)
  * true Jaccard explanation stability and SHAP-LIME consistency
  * multi-group fairness + permutation tests
  * statistical tests on the correct statistical units
  * all results written to results/ as machine-readable CSV/JSON
"""

from __future__ import annotations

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

from src.config import EXPERIMENT, ROOT, SEEDS
from src.evaluation import (
    METRIC_KEYS,
    apply_posthoc_calibration,
    bootstrap_confidence_intervals,
    compute_all_metrics,
    confusion_matrix_frame,
    friedman_nemenyi,
    mcnemar_test,
    paired_bootstrap_metric_test,
    pr_curve_frame,
    repeated_cv_scores,
    roc_curve_frame,
)
from src.explainability import (
    FeatureNameMapper,
    explain_and_check_stability,
    explanation_fidelity,
    shap_lime_consistency,
)
from src.fairness import run_fairness_suite
from src.logging_utils import RunLogger
from src.models import MODEL_SPECS, human_hyperparameters
from src.preprocessing import (
    ACTIVE_CONFIGS,
    build_preprocessor,
    load_and_clean,
    predictor_columns,
    results_dir,
    transformed_feature_names,
)
from src.tuning import RUN_GRID_SEARCH, tune_model
from src import validation


def run_dataset(cfg, logger: RunLogger) -> dict:
    logger.log("=" * 80)
    logger.log(f"RUNNING HULAAN PIPELINE ON DATASET: {cfg.name.upper()}")
    logger.log("=" * 80)

    X, y, cat_cols, num_cols, audit = load_and_clean(cfg)
    model_cat_cols, model_num_cols = predictor_columns(cat_cols, num_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=EXPERIMENT.test_size, stratify=y, random_state=SEEDS.split_seed
    )
    logger.log(
        f"[{cfg.name}] Split: train={len(X_train)}, test={len(X_test)}, "
        f"stratified={EXPERIMENT.test_size:.0%}, random_state={SEEDS.split_seed}"
    )

    all_checks = validation.check_dataset(cfg, audit)

    # ------------------------------------------------------------------
    # Fit all four models (predefined hyperparameters)
    # ------------------------------------------------------------------
    fitted_models: dict = {}
    test_metrics_rows: list = []
    curves: dict = {}
    hyper_rows: list = []
    dataset_hp: dict = {}

    for name, spec in MODEL_SPECS.items():
        preprocessor = build_preprocessor(
            model_cat_cols, model_num_cols, scale_numeric=spec["needs_scaling"]
        )
        model = tune_model(name, spec, preprocessor, X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_all_metrics(y_test, y_pred, y_proba)

        fitted_models[name] = model
        test_metrics_rows.append({"dataset": cfg.name, "model": name, **metrics})
        curves[name] = {
            "roc": roc_curve_frame(y_test, y_proba),
            "pr": pr_curve_frame(y_test, y_proba),
            "cm": confusion_matrix_frame(y_test, y_pred),
        }

        hp = human_hyperparameters(name)
        dataset_hp[name] = hp
        hyper_rows.append(
            {
                "dataset": cfg.name,
                "model": name,
                "parameter": ", ".join(f"{k}={v}" for k, v in hp.items()),
                "hyperparameter_source": spec["hyperparameter_source"],
                "grid_search_performed": RUN_GRID_SEARCH,
                "random_seed": SEEDS.model_seed,
            }
        )
        logger.register_hyperparameters(
            f"{cfg.name}::{name}", {"params": hp, "source": spec["hyperparameter_source"]}
        )
        logger.register_model(f"{cfg.name}::{name}", {"family": name, "uses_scaling": spec["needs_scaling"]})

    # ------------------------------------------------------------------
    # Dataset summary + leakage checks
    # ------------------------------------------------------------------
    dataset_summary = {
        "dataset": cfg.name,
        "total_n": len(X),
        "train_n": len(X_train),
        "test_n": len(X_test),
        "attrition_count": int((y == 1).sum()),
        "non_attrition_count": int((y == 0).sum()),
        "attrition_pct": float(100 * y.mean()),
        "n_predictors": audit["n_predictors"],
        "random_seed": SEEDS.primary_seed,
        "split_seed": SEEDS.split_seed,
        "test_size": EXPERIMENT.test_size,
    }
    logger.register_dataset(
        cfg.name,
        {
            "path": audit["path"],
            "raw_rows": audit["raw_rows"],
            "rows": audit["rows_after_cleaning"],
            "n_predictors": audit["n_predictors"],
            "train_n": len(X_train),
            "test_n": len(X_test),
            "attrition_count": audit["attrition_count"],
            "non_attrition_count": audit["non_attrition_count"],
            "excluded_fields": audit["excluded_admin_or_dropped"],
            "predictors": audit["predictors"],
        },
    )

    for name, model in fitted_models.items():
        all_checks.extend(
            validation.check_leakage(
                cfg, X_train, X_test, y_train, y_test, model, total_n=len(X)
            )
        )
        break  # pipeline structure is identical across models

    # ------------------------------------------------------------------
    # Model selection (criterion stated explicitly)
    # ------------------------------------------------------------------
    metrics_df = pd.DataFrame(test_metrics_rows)
    best_name = str(metrics_df.sort_values("roc_auc", ascending=False)["model"].iloc[0])
    best_model = fitted_models[best_name]
    best_row = metrics_df[metrics_df["model"] == best_name].iloc[0]
    best_auc = float(best_row["roc_auc"])
    logger.log(
        f"[{cfg.name}] Model selection: '{best_name}' (criterion = highest holdout test ROC-AUC "
        f"= {best_auc:.4f})"
    )
    logger.register_metrics(
        f"{cfg.name}::{best_name}",
        {
            k: float(best_row[k])
            for k in METRIC_KEYS
            if k in metrics_df.columns
        },
    )

    # ------------------------------------------------------------------
    # Bootstrap CIs for every model
    # ------------------------------------------------------------------
    ci_rows = []
    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        ci = bootstrap_confidence_intervals(y_test, y_pred, y_proba)
        ci.insert(0, "dataset", cfg.name)
        ci.insert(1, "model", name)
        ci_rows.append(ci)
    ci_df = pd.concat(ci_rows, ignore_index=True)

    # ------------------------------------------------------------------
    # Calibration (training-only isotonic) for every model
    # ------------------------------------------------------------------
    calib_rows, calib_curve_rows = [], []
    for name, model in fitted_models.items():
        _, report, bins = apply_posthoc_calibration(
            f"{cfg.name}::{name}", model, X_train, y_train, X_test, y_test
        )
        report["dataset"] = cfg.name
        report["model"] = name
        report["selection_threshold"] = 0.5
        report["threshold_selected_using_test_labels"] = False
        report["selection_threshold_source"] = "sklearn default (0.5); not tuned on test data"
        calib_rows.append(report)
        bins.insert(0, "dataset", cfg.name)
        calib_curve_rows.append(bins)
    calib_df = pd.DataFrame(calib_rows)
    calib_bins_df = pd.concat(calib_curve_rows, ignore_index=True)

    # ------------------------------------------------------------------
    # Explainability (best model only, as in the original design)
    # ------------------------------------------------------------------
    prep = best_model.named_steps["prep"]
    feature_names = transformed_feature_names(prep, model_cat_cols, model_num_cols)
    mapper = FeatureNameMapper(feature_names)

    shap_values, stability_summary, stability_df, _ = explain_and_check_stability(
        cfg, best_model, X_train, X_test, mapper
    )
    consistency_mean, consistency_df = shap_lime_consistency(
        cfg, best_model, X_train, X_test, mapper
    )
    fidelity = explanation_fidelity(cfg, best_model, X_train, X_test)

    global_imp = np.abs(shap_values).mean(axis=0)
    shap_global = pd.DataFrame(
        {
            "dataset": cfg.name,
            "model": best_name,
            "feature_index": range(len(feature_names)),
            "feature_name": feature_names,
            "mean_abs_shap": global_imp,
        }
    )
    # Per-instance local explanations (top contributors) for auditability.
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
    shap_local = pd.DataFrame(local_rows)

    stability_out = pd.DataFrame([stability_summary])
    stability_out.insert(0, "dataset", cfg.name)
    stability_out.insert(1, "model", best_name)
    per_resample = stability_df.copy()
    per_resample.insert(0, "dataset", cfg.name)
    per_resample.insert(1, "model", best_name)

    consistency_summary = pd.DataFrame(
        [
            {
                "dataset": cfg.name,
                "model": best_name,
                "n_instances": len(consistency_df),
                "top_k": EXPERIMENT.shap_lime_top_k,
                "mean_jaccard": consistency_mean,
                "std_jaccard": float(consistency_df["jaccard_similarity"].std(ddof=1))
                if len(consistency_df) > 1
                else 0.0,
                "metric": "Jaccard similarity = |A ∩ B| / |A ∪ B| on canonical feature indices",
                "lime_num_samples": EXPERIMENT.lime_num_samples,
                "lime_random_state": SEEDS.lime_seed,
            }
        ]
    )

    all_checks.extend(validation.check_xai(cfg, mapper, shap_values, consistency_df))

    # ------------------------------------------------------------------
    # Fairness (best model only, reported explicitly as such)
    # ------------------------------------------------------------------
    subgroup_df, perm_df = run_fairness_suite(
        best_name, y_test, best_model.predict(X_test), X_test, cfg.sensitive_cols
    )
    if len(subgroup_df):
        subgroup_df.insert(0, "dataset", cfg.name)
        subgroup_df["selection_criterion"] = f"highest holdout test ROC-AUC ({best_auc:.4f})"
    if len(perm_df):
        perm_df.insert(0, "dataset", cfg.name)
    all_checks.extend(validation.check_fairness(cfg, subgroup_df))

    # ------------------------------------------------------------------
    # Statistical tests
    # ------------------------------------------------------------------
    stat_rows = []
    ranked = metrics_df.sort_values("roc_auc", ascending=False)["model"].tolist()
    m1, m2 = ranked[0], ranked[1]
    stat_rows.append(
        {
            "dataset": cfg.name,
            "test": "McNemar",
            "comparison": f"{m1} vs {m2}",
            "statistical_unit": "paired binary predictions on the same holdout observations",
            "statistic": None,
            "p_value": None,
            "notes": "",
        }
    )
    mc = mcnemar_test(
        m1, fitted_models[m1].predict(X_test), m2, fitted_models[m2].predict(X_test), y_test
    )
    stat_rows[0]["statistic"] = mc["statistic"]
    stat_rows[0]["p_value"] = mc["p_value"]
    stat_rows[0]["notes"] = (
        f"n01={mc['n_a_correct_b_wrong']}, n10={mc['n_b_correct_a_wrong']}, "
        f"n_paired={mc['n_paired_observations']}"
    )

    for metric in ("roc_auc", "pr_auc", "brier"):
        pb = paired_bootstrap_metric_test(
            m1,
            fitted_models[m1].predict_proba(X_test)[:, 1],
            m2,
            fitted_models[m2].predict_proba(X_test)[:, 1],
            y_test,
            metric=metric,
        )
        stat_rows.append(
            {
                "dataset": cfg.name,
                "test": f"paired bootstrap ({metric})",
                "comparison": f"{m1} vs {m2}",
                "statistical_unit": "holdout test observation (paired predictions)",
                "statistic": pb["observed_difference_a_minus_b"],
                "p_value": pb["p_value"],
                "notes": (
                    f"95% CI [{pb['ci_lower']:.4f}, {pb['ci_upper']:.4f}]; "
                    f"McNemar not applicable to this continuous metric"
                ),
            }
        )

    repeat_scores = {n: repeated_cv_scores(m, X_train, y_train) for n, m in fitted_models.items()}
    fr = friedman_nemenyi(repeat_scores)
    stat_rows.append(
        {
            "dataset": cfg.name,
            "test": fr["test"],
            "comparison": "all 4 models",
            "statistical_unit": fr["statistical_unit"],
            "statistic": fr["statistic"],
            "p_value": fr["p_value"],
            "notes": (
                f"n_units={fr['n_units']}; Nemenyi applied={fr['nemenyi_applied']}; "
                f"average ranks={fr['average_ranks']}"
            ),
        }
    )
    stat_df = pd.DataFrame(stat_rows)

    # ------------------------------------------------------------------
    # Persist per-dataset outputs
    # ------------------------------------------------------------------
    out_res = results_dir(cfg)
    paths = {
        "metrics": os.path.join(out_res, "metrics.csv"),
        "bootstrap_ci": os.path.join(out_res, "bootstrap_confidence_intervals.csv"),
        "calibration": os.path.join(out_res, "calibration_metrics.csv"),
        "calibration_curves": os.path.join(out_res, "calibration_curves_data.csv"),
        "stability": os.path.join(out_res, "explanation_stability.csv"),
        "stability_resamples": os.path.join(out_res, "explanation_stability_resamples.csv"),
        "consistency": os.path.join(out_res, "shap_lime_consistency.csv"),
        "consistency_instances": os.path.join(out_res, "shap_lime_consistency_instances.csv"),
        "shap_global": os.path.join(out_res, f"shap_global_{cfg.name}_{best_name.replace(' ', '_')}.csv"),
        "shap_local": os.path.join(out_res, f"shap_local_{cfg.name}_{best_name.replace(' ', '_')}.csv"),
        "feature_mapping": os.path.join(out_res, "feature_name_mapping.csv"),
        "fairness": os.path.join(out_res, "fairness_metrics.csv"),
        "fairness_perm": os.path.join(out_res, "fairness_permutation_tests.csv"),
        "stat_tests": os.path.join(out_res, "statistical_tests.csv"),
        "hyperparams": os.path.join(out_res, "final_hyperparameters.csv"),
        "dataset_summary": os.path.join(out_res, "dataset_summary.csv"),
        "curves": os.path.join(out_res, "curve_data"),
    }
    os.makedirs(paths["curves"], exist_ok=True)

    metrics_df.to_csv(paths["metrics"], index=False)
    ci_df.to_csv(paths["bootstrap_ci"], index=False)
    calib_df.to_csv(paths["calibration"], index=False)
    calib_bins_df.to_csv(paths["calibration_curves"], index=False)
    stability_out.to_csv(paths["stability"], index=False)
    per_resample.to_csv(paths["stability_resamples"], index=False)
    consistency_summary.to_csv(paths["consistency"], index=False)
    consistency_df.to_csv(paths["consistency_instances"], index=False)
    shap_global.to_csv(paths["shap_global"], index=False)
    shap_local.to_csv(paths["shap_local"], index=False)
    mapper.to_frame().to_csv(paths["feature_mapping"], index=False)
    subgroup_df.to_csv(paths["fairness"], index=False)
    perm_df.to_csv(paths["fairness_perm"], index=False)
    stat_df.to_csv(paths["stat_tests"], index=False)
    pd.DataFrame(hyper_rows).to_csv(paths["hyperparams"], index=False)
    pd.DataFrame([dataset_summary]).to_csv(paths["dataset_summary"], index=False)

    for name, d in curves.items():
        tag = name.replace(" ", "_")
        d["roc"].to_csv(os.path.join(paths["curves"], f"roc_{cfg.name}_{tag}.csv"), index=False)
        d["pr"].to_csv(os.path.join(paths["curves"], f"pr_{cfg.name}_{tag}.csv"), index=False)
        pd.DataFrame([d["cm"]]).assign(dataset=cfg.name, model=name).to_csv(
            os.path.join(paths["curves"], f"confusion_{cfg.name}_{tag}.csv"), index=False
        )

    for key, p in paths.items():
        logger.register_output(f"{cfg.name}::{key}", p)

    # Per-dataset accuracy of the surrogate (fidelity) is a diagnostic only.
    logger.log(f"[{cfg.name}] Surrogate fidelity: {fidelity:.2%}")

    return {
        "cfg": cfg,
        "metrics_df": metrics_df,
        "ci_df": ci_df,
        "calib_df": calib_df,
        "calib_bins": calib_bins_df,
        "stability": stability_out,
        "stability_resamples": per_resample,
        "consistency": consistency_summary,
        "consistency_instances": consistency_df,
        "shap_global": shap_global,
        "fairness": subgroup_df,
        "fairness_perm": perm_df,
        "stat_tests": stat_df,
        "hyperparams": pd.DataFrame(hyper_rows),
        "dataset_summary": pd.DataFrame([dataset_summary]),
        "curves": curves,
        "best_name": best_name,
        "best_auc": best_auc,
        "fidelity": fidelity,
        "checks": all_checks,
    }


def main():
    os.chdir(ROOT)
    np.random.seed(SEEDS.primary_seed)
    logger = RunLogger(ROOT)
    logger.log(f"Working directory: {ROOT}")
    logger.log(f"RUN_GRID_SEARCH = {RUN_GRID_SEARCH} (False = predefined/fixed hyperparameters)")

    runs: dict = {}
    skipped: list[str] = []
    for cfg in ACTIVE_CONFIGS:
        if not os.path.exists(cfg.path):
            logger.log(f"[{cfg.name}] SKIPPED - file not found: {cfg.path}")
            skipped.append(cfg.name)
            continue
        runs[cfg.name] = run_dataset(cfg, logger)

    if not runs:
        logger.log("\nNo datasets found. Place the dataset files under data/ and re-run.")
        logger.close()
        return

    # ---- aggregate into results/ -------------------------------------
    agg = os.path.join(ROOT, "results")
    os.makedirs(agg, exist_ok=True)

    test_metrics = pd.concat([r["metrics_df"] for r in runs.values()], ignore_index=True)
    test_metrics.to_csv(os.path.join(agg, "test_metrics.csv"), index=False)

    ci = pd.concat([r["ci_df"] for r in runs.values()], ignore_index=True)
    ci.to_csv(os.path.join(agg, "bootstrap_confidence_intervals.csv"), index=False)

    calib = pd.concat([r["calib_df"] for r in runs.values()], ignore_index=True)
    calib.to_csv(os.path.join(agg, "calibration_metrics.csv"), index=False)

    calib_bins = pd.concat([r["calib_bins"] for r in runs.values()], ignore_index=True)
    calib_bins.to_csv(os.path.join(agg, "calibration_curves_data.csv"), index=False)

    stability = pd.concat([r["stability"] for r in runs.values()], ignore_index=True)
    stability.to_csv(os.path.join(agg, "explanation_stability.csv"), index=False)

    consistency = pd.concat([r["consistency"] for r in runs.values()], ignore_index=True)
    consistency.to_csv(os.path.join(agg, "shap_lime_consistency.csv"), index=False)

    fairness = pd.concat([r["fairness"] for r in runs.values() if len(r["fairness"])], ignore_index=True)
    fairness.to_csv(os.path.join(agg, "fairness_metrics.csv"), index=False)

    perm = pd.concat([r["fairness_perm"] for r in runs.values() if len(r["fairness_perm"])], ignore_index=True)
    perm.to_csv(os.path.join(agg, "fairness_permutation_tests.csv"), index=False)

    stat = pd.concat([r["stat_tests"] for r in runs.values()], ignore_index=True)
    stat.to_csv(os.path.join(agg, "statistical_tests.csv"), index=False)

    hp = pd.concat([r["hyperparams"] for r in runs.values()], ignore_index=True)
    hp.to_csv(os.path.join(agg, "final_hyperparameters.csv"), index=False)

    summary = pd.concat([r["dataset_summary"] for r in runs.values()], ignore_index=True)
    summary.to_csv(os.path.join(agg, "dataset_summary.csv"), index=False)

    checks = validation.collect_all_checks([c for r in runs.values() for c in r["checks"]])
    checks.to_csv(os.path.join(agg, "validation_checks.csv"), index=False)
    check_summary = validation.summarise(checks)

    # SHAP global importance for every (dataset, model) pair that was explained.
    shap_all = pd.concat([r["shap_global"] for r in runs.values()], ignore_index=True)
    shap_all.to_csv(os.path.join(agg, "shap_global_importance.csv"), index=False)

    for f in [
        "test_metrics.csv",
        "bootstrap_confidence_intervals.csv",
        "calibration_metrics.csv",
        "calibration_curves_data.csv",
        "explanation_stability.csv",
        "shap_lime_consistency.csv",
        "fairness_metrics.csv",
        "fairness_permutation_tests.csv",
        "statistical_tests.csv",
        "final_hyperparameters.csv",
        "dataset_summary.csv",
        "shap_global_importance.csv",
        "validation_checks.csv",
    ]:
        logger.register_output(f"aggregate::{f}", os.path.join(agg, f))

    # ---- console summary ---------------------------------------------
    logger.log("\n" + "=" * 80)
    logger.log("PREDICTIVE PERFORMANCE (test metrics)")
    logger.log("=" * 80)
    logger.log(test_metrics.round(4).to_string(index=False))
    logger.log("\nDATASET SUMMARY")
    logger.log(summary.to_string(index=False))
    logger.log("\nVALIDATION CHECKS")
    logger.log(
        f"    {check_summary['n_passed']}/{check_summary['n_checks']} passed; "
        f"all_passed={check_summary['all_passed']}"
    )
    for _, row in checks[~checks["passed"]].iterrows():
        logger.log(f"    FAILED: {row['check']} -> {row['detail']}")
    logger.log("\nBest models (highest holdout test ROC-AUC):")
    for name, r in runs.items():
        logger.log(f"    {name}: {r['best_name']} (test ROC-AUC = {r['best_auc']:.4f})")
    if skipped:
        logger.log(f"\nSKIPPED datasets (file missing): {skipped}")

    logger.register("validation_summary", check_summary)
    logger.register("skipped_datasets", skipped)
    manifest_path = logger.close()
    logger.log(f"\nReproducibility manifest: {manifest_path}")
    logger.log(f"Run log                : {os.path.join(agg, 'pipeline_run.log')}")


if __name__ == "__main__":
    main()
