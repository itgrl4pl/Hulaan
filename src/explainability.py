"""
SHAP / LIME explanations and SHAP-LIME consistency.

CRITICAL METHODOLOGICAL FIX (Section 3.5 / 4.3)
-----------------------------------------------
The previous implementation compared raw LIME explanation strings (e.g.
"OverTime_Yes <= 0.00", "EnvironmentSatisfaction <= -0.66") directly against
one-hot SHAP feature names. Because LIME discretises continuous features and
emits strings of the form "<feature> <op> <value>", a naive string match either
failed (yielding an artificially low / zero overlap) or, worse, matched on
accidental substrings.

Here we build a DETERMINISTIC mapping from each LIME explanation back to the
CANONICAL TRANSFORMED-FEATURE INDEX used by SHAP:

  * The LIME explainer is constructed on the SAME preprocessed matrix that SHAP
    consumes, with `feature_names = canonical_feature_names` (the exact
    one-hot / numeric names in column order).
  * We set `discretize_continuous=False` so LIME explains in terms of the SAME
    numeric features SHAP uses. This makes every LIME explanation key a literal
    feature name that maps 1:1 onto a SHAP column index.
  * A `FeatureNameMapper` records the index <-> name mapping and is used for
    both the local explanation and the SHAP-LIME consistency computation. The
    mapping is saved so the comparison is auditable.

Configuration (Section 3.5):
  * LIME: num_samples=5000, random_state=42 (explicit, not library defaults).
  * SHAP: TreeExplainer for tree models, LinearExplainer for Logistic Regression.
  * No administrative identifiers appear in the explanation feature space
    (they were removed in preprocessing).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .config import EXPERIMENT, SEEDS
from .preprocessing import _densify
from .stability import explanation_stability, jaccard_similarity, summarise_stability


class FeatureNameMapper:
    """
    Deterministic mapping between transformed feature indices and their canonical
    one-hot / numeric names, plus a robust LIME-key -> index resolver.
    """

    def __init__(self, feature_names: list[str]):
        self.feature_names = list(feature_names)
        self.name_to_index = {name: i for i, name in enumerate(self.feature_names)}

    def __len__(self) -> int:
        return len(self.feature_names)

    def resolve_lime_keys(self, lime_keys: list[str]) -> set[int]:
        """
        Map a list of LIME explanation keys (feature-name strings) to canonical
        indices. With discretize_continuous=False every LIME key is exactly a
        feature name; we still normalise whitespace and fall back to a
        longest-prefix match to be robust to any residual formatting.
        """
        indices: set[int] = set()
        for key in lime_keys:
            name = str(key).strip()
            if name in self.name_to_index:
                indices.add(self.name_to_index[name])
                continue
            # Defensive: strip any trailing comparison operator if present.
            cleaned = re.split(r"[<>=]", name)[0].strip()
            if cleaned in self.name_to_index:
                indices.add(self.name_to_index[cleaned])
                continue
            # Longest-prefix match against the canonical names.
            matches = [i for i, fn in enumerate(self.feature_names) if fn.startswith(cleaned)]
            if matches:
                indices.add(matches[0])
        return indices

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"feature_index": range(len(self.feature_names)), "feature_name": self.feature_names}
        )


SHAP_MAX_BACKGROUND = 100


def _make_shap_explainer(clf, X_train_t):
    """
    TreeExplainer for tree models, LinearExplainer for Logistic Regression.

    The interventional background set is capped at SHAP_MAX_BACKGROUND rows
    (drawn deterministically from the head of the transformed TRAINING matrix,
    which is a fixed shuffle given the seeded split) so the explainer does not
    rebuild a large masker on every call. The background set is derived from
    training data only, so this introduces no leakage.
    """
    if isinstance(clf, LogisticRegression):
        background = np.asarray(X_train_t)[:SHAP_MAX_BACKGROUND]
        return shap.LinearExplainer(clf, background, feature_perturbation="interventional")
    return shap.TreeExplainer(clf)


def _shap_values_for(explainer, X):
    """Return SHAP values for the positive class as a 2-D (n, p) array."""
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    return np.asarray(sv)


def _local_shap_topk(explainer, x_row, k):
    sv = _shap_values_for(explainer, x_row.reshape(1, -1))[0]
    top = set(np.argsort(np.abs(sv))[::-1][:k].tolist())
    return top, sv


def explain_and_check_stability(
    cfg, model, X_train, X_test, mapper: FeatureNameMapper
):
    """
    Compute SHAP values, global importance, and bootstrap explanation stability
    using the TRUE Jaccard similarity. Returns:
        shap_values (n_test, p), stability_summary (dict), stability_df (DataFrame)
    """
    X_train_t = model.named_steps["prep"].transform(X_train)
    X_test_t = model.named_steps["prep"].transform(X_test)
    clf = model.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        X_train_t = _densify(X_train_t)
        X_test_t = _densify(X_test_t)

    explainer = _make_shap_explainer(clf, X_train_t)
    shap_values = _shap_values_for(explainer, X_test_t)

    global_importance = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(global_importance)[::-1][: EXPERIMENT.stability_top_k]
    print(f"\n[{cfg.name}] [3.5] Top {EXPERIMENT.stability_top_k} SHAP features (global):")
    for i in top_idx:
        print(f"    {mapper.feature_names[i]}: {global_importance[i]:.4f}")

    stability_df = explanation_stability(
        shap_values,
        top_k=EXPERIMENT.stability_top_k,
        n_bootstrap=EXPERIMENT.n_bootstrap_stability,
        seed=SEEDS.bootstrap_seed,
    )
    stability_summary = summarise_stability(
        stability_df, EXPERIMENT.stability_top_k, SEEDS.bootstrap_seed
    )
    print(
        f"[{cfg.name}] [3.5] Explanation stability (TRUE Jaccard, top-"
        f"{EXPERIMENT.stability_top_k}): mean = {stability_summary['mean_jaccard']:.4f} "
        f"[{stability_summary['ci_lower']:.4f}, {stability_summary['ci_upper']:.4f}]"
    )
    return shap_values, stability_summary, stability_df, explainer


def _build_lime_explainer(X_train_t, mapper: FeatureNameMapper):
    """
    LIME explainer configured explicitly (not relying on defaults):
      * num_samples = EXPERIMENT.lime_num_samples (5000) passed at explain time
      * random_state = SEEDS.lime_seed (42)
      * discretize_continuous = False so explanations use the SAME numeric
        features SHAP uses, giving a deterministic 1:1 index mapping.
    """
    return LimeTabularExplainer(
        np.asarray(X_train_t),
        feature_names=mapper.feature_names,
        class_names=["Stay", "Leave"],
        discretize_continuous=False,
        random_state=SEEDS.lime_seed,
    )


def explanation_fidelity(cfg, model, X_train, X_test) -> float:
    """Surrogate-tree fidelity against the black-box pipeline predictions."""
    black_box_train_preds = model.predict(X_train)
    surrogate = DecisionTreeClassifier(max_depth=4, random_state=SEEDS.model_seed)
    X_train_enc = pd.get_dummies(X_train, drop_first=True)
    X_test_enc = pd.get_dummies(X_test, drop_first=True).reindex(
        columns=X_train_enc.columns, fill_value=0
    )
    surrogate.fit(X_train_enc, black_box_train_preds)
    surrogate_test_preds = surrogate.predict(X_test_enc)
    black_box_test_preds = model.predict(X_test)
    from sklearn.metrics import accuracy_score

    fidelity = accuracy_score(black_box_test_preds, surrogate_test_preds)
    print(
        f"[{cfg.name}] [3.7 Fidelity] Surrogate agrees with black-box predictions "
        f"on {fidelity:.2%} of test instances."
    )
    return float(fidelity)


def shap_lime_consistency(
    cfg, model, X_train, X_test, mapper: FeatureNameMapper
) -> tuple[float, pd.DataFrame]:
    """
    SHAP-LIME consistency using the CORRECTED feature-name mapping.

    For each evaluated held-out instance:
      1. top-k SHAP feature indices (from |SHAP| on that instance);
      2. top-k LIME feature INDICES (resolved through FeatureNameMapper, i.e. the
         same canonical transformed-feature namespace SHAP uses);
      3. true Jaccard similarity J(A,B) = |A∩B| / |A∪B|;
      4. aggregate mean / sd / n across instances.

    Returns (mean_jaccard, per-instance DataFrame).
    """
    k = EXPERIMENT.shap_lime_top_k
    clf = model.named_steps["clf"]
    X_test_t = model.named_steps["prep"].transform(X_test)
    X_train_t = model.named_steps["prep"].transform(X_train)
    if isinstance(clf, LogisticRegression):
        X_train_t = _densify(X_train_t)
        X_test_t = _densify(X_test_t)

    shap_explainer = _make_shap_explainer(clf, X_train_t)
    lime_explainer = _build_lime_explainer(X_train_t, mapper)

    rng = np.random.RandomState(SEEDS.lime_seed)
    n_instances = min(EXPERIMENT.shap_lime_instances, X_test_t.shape[0])
    idxs = rng.choice(X_test_t.shape[0], size=n_instances, replace=False)
    idxs = np.sort(idxs)

    # Batched SHAP call: all local SHAP values in one pass (avoids rebuilding
    # the interventional masker once per instance).
    local_shap = _shap_values_for(shap_explainer, X_test_t[idxs])

    rows = []
    for row_pos, i in enumerate(idxs):
        sv = local_shap[row_pos]
        shap_top = set(np.argsort(np.abs(sv))[::-1][:k].tolist())
        exp = lime_explainer.explain_instance(
            X_test_t[i],
            clf.predict_proba,
            num_features=k,
            num_samples=EXPERIMENT.lime_num_samples,
        )
        # LIME returns (feature_description, weight); feature_description is the
        # exact canonical feature name (discretize_continuous=False).
        lime_keys = [f for f, _ in exp.as_list()]
        lime_top = mapper.resolve_lime_keys(lime_keys)
        jac = jaccard_similarity(shap_top, lime_top)
        rows.append(
            {
                "instance_index": int(i),
                "shap_topk_features": "|".join(mapper.feature_names[j] for j in sorted(shap_top)),
                "lime_topk_features": "|".join(mapper.feature_names[j] for j in sorted(lime_top)),
                "shap_topk_indices": "|".join(str(j) for j in sorted(shap_top)),
                "lime_topk_indices": "|".join(str(j) for j in sorted(lime_top)),
                "jaccard_similarity": float(jac),
                "n_intersection": len(shap_top & lime_top),
                "n_union": len(shap_top | lime_top),
            }
        )

    consistency_df = pd.DataFrame(rows)
    mean_j = float(consistency_df["jaccard_similarity"].mean())
    std_j = float(consistency_df["jaccard_similarity"].std(ddof=1)) if len(rows) > 1 else 0.0
    print(
        f"[{cfg.name}] [3.5 Consistency] Mean SHAP/LIME top-{k} Jaccard across "
        f"{len(rows)} test instances: {mean_j:.4f} (sd {std_j:.4f})"
    )
    return mean_j, consistency_df
