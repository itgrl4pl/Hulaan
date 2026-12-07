"""
Central experiment configuration and seed management.

Every stochastic component in the pipeline (train/test split, cross-validation,
SMOTE, model fitting, bootstrap resampling, LIME perturbation, permutation
testing) reads its seed from here so the seed is never duplicated inconsistently
across modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_DIR = os.path.join(ROOT, "configs")
SEEDS_PATH = os.path.join(CONFIG_DIR, "seeds.yaml")
EXPERIMENT_PATH = os.path.join(CONFIG_DIR, "experiment.yaml")


@dataclass(frozen=True)
class SeedConfig:
    """Single source of truth for every random seed used in the study."""

    primary_seed: int = 42
    split_seed: int = 42
    cv_seed: int = 42
    smote_seed: int = 42
    bootstrap_seed: int = 42
    permutation_seed: int = 42
    lime_seed: int = 42
    model_seed: int = 42

    @property
    def RANDOM_SEED(self) -> int:  # noqa: N802 - kept for backwards compatibility
        return self.primary_seed


@dataclass(frozen=True)
class ExperimentConfig:
    """Experimental design constants (manuscript Section 4 protocol)."""

    test_size: float = 0.15
    cv_folds: int = 5
    n_bootstrap_ci: int = 1000
    ci_alpha: float = 0.05
    n_bootstrap_stability: int = 20
    stability_top_k: int = 10
    shap_lime_top_k: int = 5
    shap_lime_instances: int = 30
    lime_num_samples: int = 5000
    ece_n_bins: int = 10
    ece_binning: str = "equal_width"
    calibration_method: str = "isotonic"
    calibration_cv: int = 5
    fairness_n_permutations: int = 1000
    fairness_alpha: float = 0.05
    run_grid_search: bool = False


DEFAULT_SEEDS = SeedConfig()
DEFAULT_EXPERIMENT = ExperimentConfig()


def load_seeds(path: str | None = None) -> SeedConfig:
    """Load seeds.yaml if present, otherwise fall back to documented defaults."""
    path = path or SEEDS_PATH
    if not os.path.exists(path):
        return DEFAULT_SEEDS
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    known = {f: int(raw[f]) for f in SeedConfig.__dataclass_fields__ if f in raw}
    return SeedConfig(**known)


def load_experiment(path: str | None = None) -> ExperimentConfig:
    """Load experiment.yaml if present, otherwise fall back to defaults."""
    path = path or EXPERIMENT_PATH
    if not os.path.exists(path):
        return DEFAULT_EXPERIMENT
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    known = {
        f: raw[f] for f in ExperimentConfig.__dataclass_fields__ if f in raw
    }
    return ExperimentConfig(**known)


SEEDS = load_seeds()
EXPERIMENT = load_experiment()

# Backwards-compatible module-level constants
RANDOM_SEED = SEEDS.primary_seed