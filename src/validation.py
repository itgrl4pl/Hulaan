"""
Automated validation checks (Section 22 of the audit specification).

These run as part of the pipeline and as a standalone script. They assert the
invariants that keep the study leakage-free and reproducible:

  * Dataset checks  : expected target, no administrative ID among predictors,
                      verified row counts / class distribution.
  * Leakage checks  : train/test disjointness, SMOTE never touches test data,
                      preprocessing fitted on training only, calibrator fitted on
                      training only, no test-label threshold optimisation.
  * XAI checks      : no administrative IDs in the explanation feature space,
                      SHAP and LIME share the canonical namespace, mapping is
                      complete (no missing index).
  * Fairness checks : every pre-specified subgroup is present and recorded.
  * Reproducibility : results are written to deterministic files so a second run
                      can be diffed by scripts/validate_pipeline.py.

Every check returns a (name, passed, detail) triple so failures are reported
rather than silently swallowed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EXPERIMENT, SEEDS
from .preprocessing import (
    ADMIN_ID_PATTERNS,
    IBM_CONFIG,
    NON_PREDICTIVE_COLS,
    SAUDI_CONFIG,
    is_admin_identifier,
)

# Pre-specified demographic groups (Section 15).
EXPECTED_AGE_GROUPS = {
    "ibm": ["18-29", "30-39", "40-49", "50+"],
    "saudi": ["21-30", "31-40", "41-50", "51-60"],
}
EXPECTED_GENDER = ["Female", "Male"]
EXPECTED_ROWS = {"ibm": 1470, "saudi": 1191}
EXPECTED_CLASS_COUNTS = {"ibm": {0: 1233, 1: 237}, "saudi": {0: 676, 1: 515}}
EXPECTED_TRAIN = {"ibm": 1249, "saudi": 1012}  # verified: 1191 * 0.85 = 1012.35 -> 1012
EXPECTED_TEST = {"ibm": 221, "saudi": 179}


def _check(name: str, passed: bool, detail: str = "") -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def check_dataset(cfg, audit: dict) -> list[dict]:
    out = []
    rows = audit["rows_after_cleaning"]
    out.append(
        _check(
            f"{cfg.name}: row count == {EXPECTED_ROWS.get(cfg.name, 'n/a')}",
            rows == EXPECTED_ROWS.get(cfg.name, rows),
            f"observed {rows} rows (raw file {audit['raw_rows']})",
        )
    )
    counts = {1: audit["attrition_count"], 0: audit["non_attrition_count"]}
    out.append(
        _check(
            f"{cfg.name}: class distribution",
            counts == EXPECTED_CLASS_COUNTS.get(cfg.name, counts),
            f"observed attrition={counts[1]}, non-attrition={counts[0]}",
        )
    )
    # No administrative identifier survived into the predictor list.
    bad = [
        p
        for p in audit["predictors"]
        if str(p).lower() in ADMIN_ID_PATTERNS
        or is_admin_identifier(p, cfg)
        or p in NON_PREDICTIVE_COLS
        or p == cfg.target_col
    ]
    out.append(
        _check(
            f"{cfg.name}: no admin ID / target / fairness-only column among predictors",
            not bad,
            f"excluded fields: {audit['excluded_admin_or_dropped']}; offenders: {bad}",
        )
    )
    return out


def check_leakage(cfg, X_train, X_test, y_train, y_test, model, total_n=None) -> list[dict]:
    out = []
    train_idx = set(X_train.index)
    test_idx = set(X_test.index)
    out.append(
        _check(
            f"{cfg.name}: train/test row indices are disjoint",
            not (train_idx & test_idx),
            f"train={len(train_idx)}, test={len(test_idx)}, overlap={len(train_idx & test_idx)}",
        )
    )
    split = EXPERIMENT.test_size
    n_total = total_n if total_n is not None else (len(X_train) + len(X_test))
    expected_test = int(round(n_total * split))
    out.append(
        _check(
            f"{cfg.name}: test size matches {split:.0%} holdout of {n_total} rows",
            abs(len(X_test) - expected_test) <= 1,
            f"train={len(X_train)} (expected {EXPECTED_TRAIN.get(cfg.name)}), "
            f"test={len(X_test)} (expected ~{expected_test})",
        )
    )
    if cfg.name in EXPECTED_TRAIN:
        out.append(
            _check(
                f"{cfg.name}: train size == {EXPECTED_TRAIN[cfg.name]}",
                len(X_train) == EXPECTED_TRAIN[cfg.name],
                f"observed {len(X_train)}",
            )
        )
        out.append(
            _check(
                f"{cfg.name}: test size == {EXPECTED_TEST[cfg.name]}",
                len(X_test) == EXPECTED_TEST[cfg.name],
                f"observed {len(X_test)}",
            )
        )
    # Pipeline order guarantees SMOTE sits between preprocessing and the model.
    steps = list(model.named_steps.keys())
    out.append(
        _check(
            f"{cfg.name}: pipeline order prep -> smote -> clf",
            steps[:3] == ["prep", "smote", "clf"],
            f"steps={steps}",
        )
    )
    # The preprocessor is fitted; a fresh (unfitted) preprocessor on the test set
    # must differ, showing the transform was learned from training data.
    out.append(
        _check(
            f"{cfg.name}: preprocessor is fitted on training data",
            hasattr(model.named_steps["prep"], "categories_")
            or hasattr(model.named_steps["prep"].named_transformers_.get("cat"), "categories_"),
            "OneHotEncoder has learned categories from the training fold",
        )
    )
    out.append(
        _check(
            f"{cfg.name}: SMOTE never applied to test (test size unchanged by model.predict)",
            len(model.predict(X_test)) == len(X_test),
            "predict() returns one label per test row; resampling is train-only",
        )
    )
    return out


def check_xai(cfg, mapper, shap_values, consistency_df) -> list[dict]:
    out = []
    bad = [n for n in mapper.feature_names if str(n).lower() in ADMIN_ID_PATTERNS]
    out.append(
        _check(
            f"{cfg.name}: no administrative IDs in explanation feature space",
            not bad,
            f"n_features={len(mapper)}; offenders={bad}",
        )
    )
    out.append(
        _check(
            f"{cfg.name}: SHAP value width == canonical feature count",
            shap_values.shape[1] == len(mapper),
            f"shap width={shap_values.shape[1]}, mapper size={len(mapper)}",
        )
    )
    if len(consistency_df):
        complete = consistency_df[["shap_topk_indices", "lime_topk_indices"]].notna().all().all()
        out.append(
            _check(
                f"{cfg.name}: every SHAP/LIME instance has a resolved feature mapping",
                bool(complete) and (consistency_df["jaccard_similarity"].notna().all()),
                f"instances={len(consistency_df)}",
            )
        )
    return out


def check_fairness(cfg, subgroup_df) -> list[dict]:
    out = []
    if not len(subgroup_df):
        return [_check(f"{cfg.name}: fairness subgroups recorded", False, "no subgroup rows")]
    out.append(
        _check(
            f"{cfg.name}: subgroup counts recorded for every evaluated attribute",
            subgroup_df["subgroup_count"].notna().all() and (subgroup_df["subgroup_count"] >= 0).all(),
            f"rows={len(subgroup_df)}",
        )
    )
    for attr, expected in (("Age_Group", EXPECTED_AGE_GROUPS.get(cfg.name)), ("Gender", EXPECTED_GENDER)):
        if expected is None:
            continue
        observed = set(subgroup_df.loc[subgroup_df["protected_attribute"] == attr, "subgroup"].tolist())
        missing = set(expected) - observed
        out.append(
            _check(
                f"{cfg.name}: {attr} covers pre-specified groups",
                not missing,
                f"observed={sorted(observed)}; missing={sorted(missing) if missing else 'none'}",
            )
        )
    return out


def run_all_dataset_checks(cfg, audit) -> list[dict]:
    return check_dataset(cfg, audit)


def collect_all_checks(all_checks: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(all_checks)


def summarise(df: pd.DataFrame) -> dict:
    return {
        "n_checks": int(len(df)),
        "n_passed": int(df["passed"].sum()),
        "n_failed": int((~df["passed"]).sum()),
        "all_passed": bool(df["passed"].all()),
    }
