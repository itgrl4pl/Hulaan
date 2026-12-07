"""
Hyperparameter tuning (optional grid search) and model fitting.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .models import RANDOM_SEED

# Default: use manuscript locked-in best params (fast + reproducible).
# Set True only when introducing a new dataset that needs retuning.
RUN_GRID_SEARCH = False


def tune_model(
    name, spec, preprocessor, X_train, y_train, run_grid_search: bool | None = None
):
    """Fit pipeline with either grid search or locked-in best params."""
    if run_grid_search is None:
        run_grid_search = RUN_GRID_SEARCH

    pipe = ImbPipeline(
        steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_SEED)),
            ("clf", spec["estimator"]),
        ]
    )

    if run_grid_search:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        search = GridSearchCV(
            pipe, spec["param_grid"], scoring="roc_auc", cv=cv, n_jobs=-1
        )
        search.fit(X_train, y_train)
        print(f"[3.4] {name}: best params (grid search) = {search.best_params_}")
        return search.best_estimator_
    else:
        pipe.set_params(**spec["best_params"])
        pipe.fit(X_train, y_train)
        print(f"[3.4] {name}: using manuscript best params = {spec['best_params']}")
        return pipe
