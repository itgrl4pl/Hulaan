"""
Model specifications, hyperparameter grids, and locked-in best params
from the manuscript (Section 4).
"""

from __future__ import annotations

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

RANDOM_SEED = 42

MODEL_SPECS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        "needs_scaling": True,
        "param_grid": {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"]},
        "best_params": {"clf__C": 0.1, "clf__penalty": "l2"},
    },
    "Decision Tree": {
        "estimator": DecisionTreeClassifier(random_state=RANDOM_SEED),
        "needs_scaling": False,
        "param_grid": {
            "clf__max_depth": [3, 5, 8, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 5],
        },
        "best_params": {"clf__max_depth": 5, "clf__min_samples_leaf": 2},
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_SEED),
        "needs_scaling": False,
        "param_grid": {
            "clf__n_estimators": [200, 500],
            "clf__max_depth": [None, 5, 10],
            "clf__min_samples_split": [2, 5],
            "clf__class_weight": [None, "balanced"],
        },
        "best_params": {"clf__max_depth": 10, "clf__n_estimators": 200},
    },
    "XGBoost": {
        "estimator": xgb.XGBClassifier(
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            use_label_encoder=False,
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
    },
}
