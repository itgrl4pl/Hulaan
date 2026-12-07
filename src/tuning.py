"""
Model pipeline construction and fitting.

Default behaviour: PREDEFINED / FIXED hyperparameters (no search is performed).
Optional behaviour: an explicit 5-fold stratified grid search on the TRAINING
fold only (selected by `RUN_GRID_SEARCH = True`), which is never used for the
reported manuscript results.

Leakage guarantees provided here:
  * the pipeline is an `imblearn.pipeline.Pipeline`, so the order is strictly
    preprocessing -> SMOTE -> classifier inside every fit;
  * SMOTE is fitted only on the transformed TRAINING fold produced by the CV
    splitter, never on the validation fold or on the holdout test set;
  * `GridSearchCV` is fitted on X_train/y_train only.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import EXPERIMENT, SEEDS

# Default: predefined/fixed hyperparameters (reproducible, no tuning performed).
RUN_GRID_SEARCH = EXPERIMENT.run_grid_search


def build_pipeline(preprocessor, estimator, use_smote: bool = True) -> ImbPipeline:
    """Preprocessing -> (SMOTE) -> classifier, always in that order."""
    steps = [("prep", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=SEEDS.smote_seed)))
    steps.append(("clf", estimator))
    return ImbPipeline(steps=steps)


def tune_model(
    name, spec, preprocessor, X_train, y_train, run_grid_search: bool | None = None
):
    """Fit a leak-free pipeline with predefined params (or an optional search)."""
    if run_grid_search is None:
        run_grid_search = RUN_GRID_SEARCH

    pipe = build_pipeline(preprocessor, spec["estimator"], use_smote=True)

    if run_grid_search:
        cv = StratifiedKFold(
            n_splits=EXPERIMENT.cv_folds,
            shuffle=True,
            random_state=SEEDS.cv_seed,
        )
        search = GridSearchCV(
            pipe, spec["param_grid"], scoring="roc_auc", cv=cv, n_jobs=1
        )
        search.fit(X_train, y_train)
        print(f"[3.4] {name}: best params (grid search) = {search.best_params_}")
        return search.best_estimator_

    pipe.set_params(**spec["best_params"])
    pipe.fit(X_train, y_train)
    print(f"[3.4] {name}: predefined hyperparameters = {spec['best_params']}")
    return pipe