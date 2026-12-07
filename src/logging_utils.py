"""
Run logging, environment capture and reproducibility manifest.

Every field written here is read from the live interpreter / live filesystem.
Nothing is invented: if Git metadata is unavailable, `git_commit` is recorded as
null together with a note explaining why.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

from .config import EXPERIMENT, SEEDS

_TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "shap",
    "lime",
    "matplotlib",
    "seaborn",
    "fairlearn",
    "statsmodels",
    "scikit-posthocs",
    "scipy",
    "openpyxl",
    "PyYAML",
]


def package_versions() -> dict:
    import importlib.metadata as md

    versions = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = md.version(name)
        except Exception:  # pragma: no cover
            versions[name] = None
    return versions


def git_commit(root: str) -> tuple[str | None, str | None]:
    try:
        out = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode == 0:
            return out.stdout.strip(), None
        return None, "git returned non-zero (repository not initialised?)"
    except FileNotFoundError:
        return None, "git executable not found on PATH"
    except Exception as exc:  # pragma: no cover
        return None, f"git invocation failed: {exc}"


def hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "gpu": "not reported (CPU-only execution)",
    }
    try:
        import psutil  # optional dependency

        info["total_ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        info["total_ram_gb"] = "psutil not installed; not measured"
    return info


class RunLogger:
    """Writes the human-readable run log and the machine-readable manifest."""

    def __init__(self, root: str, results_dir: str = "results"):
        self.root = root
        self.results_dir = os.path.join(root, results_dir)
        os.makedirs(self.results_dir, exist_ok=True)
        self.log_path = os.path.join(self.results_dir, "pipeline_run.log")
        self.manifest_path = os.path.join(self.results_dir, "reproducibility_manifest.json")
        self._fh = open(self.log_path, "w", encoding="utf-8")

        self.commit, self.commit_note = git_commit(root)
        self.packages = package_versions()
        self.hardware = hardware_info()
        self.manifest: dict = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "project": "HULAAN — Human-centred Unified Learning for Attrition Analysis & iNterpretability",
            "git_commit": self.commit,
            "git_commit_note": self.commit_note,
            "python_version": sys.version,
            "python_executable": sys.executable,
            "os": self.hardware,
            "package_versions": self.packages,
            "seeds": dict(SEEDS.__dict__),
            "experiment_config": dict(EXPERIMENT.__dict__),
            "datasets": {},
            "models": {},
            "hyperparameters": {},
            "metrics": {},
            "output_paths": {},
        }
        self.write_header()

    # -- logging ---------------------------------------------------------
    def write_header(self):
        self.log("=" * 80)
        self.log(f"HULAAN corrected pipeline run (UTC {self.manifest['generated_utc']})")
        self.log("=" * 80)
        self.log(f"Working directory     : {self.root}")
        self.log(f"Git commit            : {self.commit or 'unavailable'} ({self.commit_note})")
        self.log(f"Python                : {sys.version.split()[0]} ({sys.executable})")
        self.log(f"OS / platform         : {self.hardware['platform']} / {self.hardware['machine']}")
        self.log(f"CPU count (logical)   : {self.hardware['logical_cpu_count']}")
        self.log(f"RAM                   : {self.hardware['total_ram_gb']}")
        self.log(f"GPU                   : {self.hardware['gpu']}")
        self.log(f"Primary seed          : {SEEDS.primary_seed}")
        self.log("-" * 80)
        self.log("Package versions:")
        for name, ver in self.packages.items():
            self.log(f"    {name:<20} {ver}")
        self.log("-" * 80)

    def log(self, message: str = ""):
        print(message)
        self._fh.write(message + "\n")
        self._fh.flush()

    def register(self, key: str, value):
        self.manifest[key] = value

    def register_dataset(self, name: str, info: dict):
        self.manifest["datasets"][name] = info

    def register_model(self, name: str, info: dict):
        self.manifest["models"][name] = info

    def register_hyperparameters(self, name: str, info: dict):
        self.manifest["hyperparameters"][name] = info

    def register_metrics(self, name: str, info: dict):
        self.manifest["metrics"][name] = info

    def register_output(self, name: str, path: str):
        self.manifest["output_paths"][name] = os.path.relpath(path, self.root).replace("\\", "/")

    def close(self):
        self._fh.close()
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(self.manifest, fh, indent=2)
        return self.manifest_path
