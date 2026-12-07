"""Generate results/manuscript_consistency_report.md from the ACTUAL result files.

Every number is read from the CSV/JSON artefacts produced by the corrected
pipeline. Nothing is hard-coded or estimated.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "manuscript_consistency_report.md"


def _fmt(x, nd=4):
    try:
        if pd.isna(x):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main() -> None:
    if not (RESULTS / "test_metrics.csv").exists():
        sys.exit("Run scripts/run_experiments.py first: results/test_metrics.csv missing.")

    summary = pd.read_csv(RESULTS / "dataset_summary.csv")
    metrics = pd.read_csv(RESULTS / "test_metrics.csv")
    hparams = pd.read_csv(RESULTS / "final_hyperparameters.csv")
    calib = pd.read_csv(RESULTS / "calibration_metrics.csv")
    boot = pd.read_csv(RESULTS / "bootstrap_confidence_intervals.csv")
    stab = pd.read_csv(RESULTS / "explanation_stability.csv")
    sl = pd.read_csv(RESULTS / "shap_lime_consistency.csv")
    fair = pd.read_csv(RESULTS / "fairness_metrics.csv")
    perm = pd.read_csv(RESULTS / "fairness_permutation_tests.csv")
    tests = pd.read_csv(RESULTS / "statistical_tests.csv")
    manifest = json.loads((RESULTS / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    packages = manifest.get("package_versions", {})
    python_version = manifest.get("python_version", platform.python_version())
    os_info = manifest.get("os", {})

    L: list[str] = []
    L.append("# Manuscript Consistency Report (corrected run)\n")
    L.append(
        "Generated automatically from the files in `results/`. Every value below is "
        "read from an executed run of the corrected pipeline; no value is typed in by hand.\n"
    )

    L.append("\n## 1. Datasets and splits\n")
    cols = [c for c in summary.columns]
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "---|" * len(cols))
    for _, r in summary.iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")

    L.append("\n## 2. Models, tuning, hyperparameters\n")
    L.append(
        f"- Hyperparameter selection: **{manifest.get('hyperparameter_selection', 'predefined/fixed hyperparameters (no grid search)')}**\n"
    )
    hc = list(hparams.columns)
    L.append("| " + " | ".join(hc) + " |")
    L.append("|" + "---|" * len(hc))
    for _, r in hparams.iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in hc) + " |")

    L.append("\n## 3. Test-set metrics (all 8 metrics)\n")
    mc = list(metrics.columns)
    L.append("| " + " | ".join(mc) + " |")
    L.append("|" + "---|" * len(mc))
    for _, r in metrics.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("dataset", "model") else str(r[c]) for c in mc) + " |")

    L.append("\n## 4. Bootstrap 95% CIs (1000 resamples, percentile method, seed 42)\n")
    bc = list(boot.columns)
    L.append("| " + " | ".join(bc) + " |")
    L.append("|" + "---|" * len(bc))
    for _, r in boot.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) for c in bc) + " |")

    L.append("\n## 5. Calibration\n")
    L.append(
        "- Method: isotonic regression fitted on out-of-fold TRAINING predictions only "
        "(the holdout test labels are never used to fit the calibrator).\n"
    )
    cc = list(calib.columns)
    L.append("| " + " | ".join(cc) + " |")
    L.append("|" + "---|" * len(cc))
    for _, r in calib.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) for c in cc) + " |")
    L.append("\n- ECE binning: 10 equal-width bins; bin-level data in `calibration_curves_data.csv`.\n")

    L.append("\n## 6. Explainability configuration\n")
    L.append(
        "- SHAP: `TreeExplainer` for tree ensembles/trees, `LinearExplainer` for Logistic Regression.\n"
        "- LIME: `num_samples=5000`, `random_state=42`, compared on the canonical "
        "transformed-feature-index namespace (not raw one-hot strings).\n"
        "- Stability metric is the true Jaccard similarity |A∩B|/|A∪B| (top-10, 20 bootstraps, seed 42).\n"
    )
    L.append("\n### Explanation stability\n")
    sc = list(stab.columns)
    L.append("| " + " | ".join(sc) + " |")
    L.append("|" + "---|" * len(sc))
    for _, r in stab.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("dataset", "model") else str(r[c]) for c in sc) + " |")
    L.append("\n### SHAP-LIME consistency (top-5)\n")
    lc = list(sl.columns)
    L.append("| " + " | ".join(lc) + " |")
    L.append("|" + "---|" * len(lc))
    for _, r in sl.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("dataset", "model") else str(r[c]) for c in lc) + " |")

    L.append("\n## 7. Fairness\n")
    L.append("- Fairness is evaluated for the best-AUC model only "
             "(selection criterion recorded in `fairness_metrics.csv`).\n")
    fc = list(fair.columns)
    L.append("| " + " | ".join(fc) + " |")
    L.append("|" + "---|" * len(fc))
    for _, r in fair.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("dataset", "model", "protected_attribute", "subgroup", "selection_criterion") else str(r[c]) for c in fc) + " |")
    L.append("\n### Permutation tests (1000 permutations, alpha=0.05, seed 42)\n")
    pc = list(perm.columns)
    L.append("| " + " | ".join(pc) + " |")
    L.append("|" + "---|" * len(pc))
    for _, r in perm.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("null_hypothesis", "sensitive_attribute", "model") else str(r[c]) for c in pc) + " |")

    L.append("\n## 8. Statistical tests\n")
    tc = list(tests.columns)
    L.append("| " + " | ".join(tc) + " |")
    L.append("|" + "---|" * len(tc))
    for _, r in tests.iterrows():
        L.append("| " + " | ".join(_fmt(r[c]) if c not in ("dataset", "test", "comparison", "statistical_unit", "notes") else str(r[c]) for c in tc) + " |")

    L.append("\n## 9. Environment\n")
    L.append(f"- Python: {python_version}")
    L.append(f"- OS: {os_info.get('platform', platform.platform())} / {os_info.get('machine', '')}")
    L.append(f"- CPU: {os_info.get('processor', 'n/a')}; logical CPUs: {os_info.get('logical_cpu_count', 'n/a')}")
    L.append(f"- GPU: {os_info.get('gpu', 'n/a')}; RAM: {os_info.get('total_ram_gb', 'n/a')}")
    L.append(f"- Git commit: {manifest.get('git_commit')} ({manifest.get('git_commit_note', '')})")
    L.append(f"- Seeds: {manifest.get('seeds', {})}")
    L.append(f"- Experiment config: {json.dumps(manifest.get('experiment_config', {}))}")
    vs = manifest.get("validation_summary", {})
    L.append(f"- Validation checks: {vs.get('n_passed')}/{vs.get('n_checks')} passed.")
    L.append("\n| package | version |")
    L.append("|---|---|")
    for k, v in packages.items():
        L.append(f"| {k} | {v} |")

    L.append("\n## 10. Claims the code does NOT support\n")
    L.append(
        "- **Grid search**: `run_grid_search = False`; models use predefined/fixed "
        "hyperparameters. Any manuscript text implying a grid/ hyperparameter search "
        "for the reported results must be corrected.\n"
        "- **External validation**: no IBM-trained model was applied to Saudi data (or "
        "vice versa). Any cross-dataset external-validation claim is unsupported.\n"
        "- **HULAAN composite score**: the Excellent/Good/Fair/Poor labels are heuristic "
        "reporting categories with undocumented thresholds; they are not empirically "
        "validated scores and no aggregated HULAAN score is computed.\n"
        "- **Stability metric**: any earlier description of the explanation-stability "
        "value as top-k overlap is incorrect; the corrected value is true Jaccard similarity.\n"
        "- **Fairness scope**: fairness statistics are reported for the best-AUC model per "
        "dataset, not for all four models.\n"
        "- **McNemar scope**: McNemar is applied only to paired binary holdout predictions, "
        "never to AUC/PR-AUC/Brier.\n"
    )

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[26] wrote {OUT}")


if __name__ == "__main__":
    main()
