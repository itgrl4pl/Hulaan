#!/usr/bin/env python
"""
Reproducibility check: run the deterministic parts of the pipeline twice with
seed 42 and confirm the outputs are identical.

    python scripts/check_reproducibility.py

This re-runs the model fitting + metric computation (the parts that must be
bit-identical under a fixed seed) and compares the resulting metric tables
across the two runs. Bootstrap / permutation / LIME results are seeded too, but
the comparison here focuses on the core predictive metrics and dataset summary,
which is where any unintended nondeterminism would first appear.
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
from src.evaluation import compute_all_metrics
from src.models import MODEL_SPECS
from src.preprocessing import (
    ACTIVE_CONFIGS,
    build_preprocessor,
    load_and_clean,
    predictor_columns,
)
from src.tuning import tune_model


def one_pass() -> pd.DataFrame:
    rows = []
    for cfg in ACTIVE_CONFIGS:
        if not os.path.exists(cfg.path):
            continue
        X, y, cat, num, _ = load_and_clean(cfg)
        mcat, mnum = predictor_columns(cat, num)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=EXPERIMENT.test_size, stratify=y, random_state=SEEDS.split_seed
        )
        for name, spec in MODEL_SPECS.items():
            pre = build_preprocessor(mcat, mnum, scale_numeric=spec["needs_scaling"])
            model = tune_model(name, spec, pre, Xtr, ytr)
            m = compute_all_metrics(yte, model.predict(Xte), model.predict_proba(Xte)[:, 1])
            rows.append({"dataset": cfg.name, "model": name, **m})
    return pd.DataFrame(rows)


def main():
    os.chdir(ROOT)
    np.random.seed(SEEDS.primary_seed)
    print("Run 1 ...")
    a = one_pass()
    np.random.seed(SEEDS.primary_seed)
    print("Run 2 ...")
    b = one_pass()

    a = a.sort_values(["dataset", "model"]).reset_index(drop=True)
    b = b.sort_values(["dataset", "model"]).reset_index(drop=True)
    identical = a.equals(b)
    print("\nDeterministic across two seeded runs:", identical)
    if not identical:
        print(a.compare(b))
    else:
        print(a.round(10).to_string(index=False))
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
