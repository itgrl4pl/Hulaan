"""
SHAP / LIME explanations, fidelity, and SHAP–LIME consistency.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from .models import RANDOM_SEED
from .preprocessing import _densify, out_dir


def explain_and_check_stability(
    cfg, model, X_train, X_test, feature_names, n_bootstrap: int = 20
):
    X_train_t = model.named_steps["prep"].transform(X_train)
    X_test_t = model.named_steps["prep"].transform(X_test)
    clf = model.named_steps["clf"]

    if isinstance(clf, LogisticRegression):
        X_train_t = _densify(X_train_t)
        X_test_t = _densify(X_test_t)
        explainer = shap.LinearExplainer(
            clf, X_train_t, feature_perturbation="interventional"
        )
        shap_values = explainer.shap_values(X_test_t)
    else:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_test_t)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    global_importance = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(global_importance)[::-1][:10]
    print(f"\n[{cfg.name}] [3.5/4.3] Top 10 SHAP features (global):")
    for i in top_idx:
        fname = feature_names[i] if i < len(feature_names) else f"feat_{i}"
        print(f"    {fname}: {global_importance[i]:.4f}")

    rankings = []
    rng = np.random.RandomState(RANDOM_SEED)
    top_idx_set = set(top_idx.tolist())
    for _ in range(n_bootstrap):
        idx = rng.choice(len(X_test_t), size=len(X_test_t), replace=True)
        sv_b = explainer.shap_values(X_test_t[idx])
        if isinstance(sv_b, list):
            sv_b = sv_b[1]
        imp_b = np.abs(sv_b).mean(axis=0)
        rankings.append(set(np.argsort(imp_b)[::-1][:10]))

    overlaps = [len(top_idx_set & r) / 10 for r in rankings]
    stability = float(np.mean(overlaps))
    print(
        f"[{cfg.name}] [3.5/3.7] Explanation stability: mean top-10 overlap across "
        f"{n_bootstrap} bootstrap resamples = {stability:.2%} "
        f"(std {np.std(overlaps):.2%})"
    )

    lime_explainer = LimeTabularExplainer(
        X_train_t,
        feature_names=feature_names,
        class_names=["Stay", "Leave"],
        discretize_continuous=True,
        random_state=RANDOM_SEED,
    )
    exp = lime_explainer.explain_instance(
        X_test_t[0], clf.predict_proba, num_features=10
    )
    print(f"\n[{cfg.name}] [3.5] LIME explanation for one held-out employee (index 0):")
    for feat, weight in exp.as_list():
        print(f"    {feat}: {weight:.4f}")

    return shap_values, stability, overlaps


def explanation_fidelity(cfg, model, X_train, X_test):
    black_box_train_preds = model.predict(X_train)
    surrogate = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_SEED)
    X_train_enc = pd.get_dummies(X_train, drop_first=True)
    X_test_enc = pd.get_dummies(X_test, drop_first=True).reindex(
        columns=X_train_enc.columns, fill_value=0
    )
    surrogate.fit(X_train_enc, black_box_train_preds)
    surrogate_test_preds = surrogate.predict(X_test_enc)
    black_box_test_preds = model.predict(X_test)
    fidelity = accuracy_score(black_box_test_preds, surrogate_test_preds)
    print(
        f"[{cfg.name}] [3.7 Fidelity] Surrogate agrees with black-box predictions "
        f"on {fidelity:.2%} of test instances."
    )
    return fidelity


def shap_lime_consistency(
    cfg, model, X_train, X_test, feature_names, n_instances: int = 30, k: int = 5
):
    clf = model.named_steps["clf"]
    X_test_t = model.named_steps["prep"].transform(X_test)
    X_train_t = model.named_steps["prep"].transform(X_train)

    if isinstance(clf, LogisticRegression):
        X_train_t = _densify(X_train_t)
        X_test_t = _densify(X_test_t)
        shap_explainer = shap.LinearExplainer(
            clf, X_train_t, feature_perturbation="interventional"
        )
    else:
        shap_explainer = shap.TreeExplainer(clf)

    lime_explainer = LimeTabularExplainer(
        X_train_t,
        feature_names=feature_names,
        class_names=["Stay", "Leave"],
        discretize_continuous=True,
        random_state=RANDOM_SEED,
    )

    rng = np.random.RandomState(RANDOM_SEED)
    idxs = rng.choice(
        X_test_t.shape[0], size=min(n_instances, X_test_t.shape[0]), replace=False
    )

    jaccards = []
    for i in idxs:
        sv = shap_explainer.shap_values(X_test_t[i : i + 1])
        if isinstance(sv, list):
            sv = sv[1]
        shap_top = set(np.argsort(np.abs(sv[0]))[::-1][:k])

        exp = lime_explainer.explain_instance(
            X_test_t[i], clf.predict_proba, num_features=k
        )
        lime_top_names = [
            f.split(" ")[0].split("<")[0].split(">")[0].split("=")[0].strip()
            for f, _ in exp.as_list()
        ]
        lime_top = {
            j for j, fn in enumerate(feature_names) if fn in lime_top_names
        }

        union = shap_top | lime_top
        jaccards.append(len(shap_top & lime_top) / len(union) if union else 0.0)

    mean_jaccard = float(np.mean(jaccards))
    print(
        f"[{cfg.name}] [3.7 Consistency] Mean SHAP/LIME top-{k} feature overlap "
        f"across {len(idxs)} test instances: {mean_jaccard:.2%}"
    )
    return mean_jaccard, jaccards


def plot_shap_summary(cfg, shap_values, X_test_t, feature_names, name):
    plt.figure()
    shap.summary_plot(
        shap_values, X_test_t, feature_names=feature_names, show=False
    )
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_shap_beeswarm_{name.replace(' ', '_')}.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test_t,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        f"{out_dir(cfg)}/fig_shap_bar_{name.replace(' ', '_')}.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()
