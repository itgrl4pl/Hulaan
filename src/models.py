"""
Model specifications and predefined (fixed) hyperparameters.

IMPORTANT METHODOLOGICAL NOTE
-----------------------------
`RUN_GRID_SEARCH` is False for the reported experiments. The four model
families therefore use PREDEFINED / FIXED hyperparameters. No grid search,
random search or Bayesian optimisation was executed to produce the reported
results, and the manuscript must not describe this as hyperparameter tuning.

The `param_grid` entries are retained only so an optional search can be run
explicitly (RUN_GRID_SEARCH=True); they are NOT used in the default pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .config import SEEDS

RANDOM_SEED = SEEDS.primary_seed  # backwards-compatible alias


@dataclass(frozen=True)
class ModelSpec:
    estimator: object
    needs_scaling: bool
    best_params: dict
    param_grid: dict
    hyperparameter_source: str


def _specs() -> dict[str, dict]:
    seed = SEEDS.model_seed
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=seed),
            "needs_scaling": True,
            "param_grid": {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"]},
            "best_params": {"clf__C": 0.1, "clf__penalty": "l2"},
            "hyperparameter_source": "predefined (fixed)",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=seed),
            "needs_scaling": False,
            "param_grid": {
                "clf__max_depth": [3, 5, 8, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 5],
            },
            "best_params": {"clf__max_depth": 5, "clf__min_samples_leaf": 2},
            "hyperparameter_source": "predefined (fixed)",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=1),
            "needs_scaling": False,
            "param_grid": {
                "clf__n_estimators": [200, 500],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5],
                "clf__class_weight": [None, "balanced"],
            },
            "best_params": {"clf__max_depth": 10, "clf__n_estimators": 200},
            "hyperparameter_source": "predefined (fixed)",
        },
        "XGBoost": {
            "estimator": xgb.XGBClassifier(
                random_state=seed,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
            ),
            "needs_scaling": False,
            "param_grid": {
                "clf__n_estimators": [200, 500],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [3, 5, 7],
                "clf__subsample": [0.8, 1.0],
            },
            "best_params": {
                "clf__learning_rate": 0.03,
                "clf__max_depth": 3,
                "clf__n_estimators": 500,
                "clf__subsample": 0.8,
            },
            "hyperparameter_source": "predefined (fixed)",
        },
    }


MODEL_SPECS: dict[str, dict] = _specs()


def human_hyperparameters(model_name: str) -> dict:
    """
    Strip the pipeline step prefix ('clf__', 'smote__', ...) from the stored
    parameters so the final hyperparameters file is readable.
    """
    best = MODEL_SPECS[model_name]["best_params"]
    return {k.split("__", 1)[-1]: v for k, v in best.items()}