"""
Dataset configuration, loading, cleaning, and preprocessor construction.

Design rules enforced here (manuscript Section 3.2 / 4.1):
  * Administrative identifiers (EmployeeNumber, ID, ...) are removed BEFORE any
    modelling, encoding, scaling, SMOTE or feature-selection step. They may be
    kept aside for record tracing only, never as predictors.
  * Constant / non-informative fields (EmployeeCount, StandardHours, Over18) are
    removed for the IBM dataset.
  * The target column is never a predictor.
  * Demographic band columns created for fairness auditing (Age_Group) are
    sensitive attributes, NOT predictors.
  * All data-driven transforms (encoding, scaling) are wrapped in a
    ColumnTransformer that is fitted inside the training fold only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Column-name patterns that identify administrative / record-tracing fields.
ADMIN_ID_PATTERNS = (
    "employeenumber",
    "employeeid",
    "employee_id",
    "id",
    "record_id",
    "index",
    "rowid",
    "uuid",
)

# Columns that exist only to create the fairness age bands, never predictors.
NON_PREDICTIVE_COLS = ("Age_Group",)


@dataclass
class DatasetConfig:
    name: str  # short id used in filenames, e.g. "ibm"
    path: str
    target_col: str
    positive_map: dict  # maps raw target values -> {0,1}
    drop_cols: list[str] = field(default_factory=list)
    admin_id_cols: list[str] = field(default_factory=list)
    sensitive_cols: list[str] = field(default_factory=lambda: ["Gender"])
    age_col: str | None = "Age"  # set None if no Age column
    age_bins: list | None = None  # used when age_col holds RAW years
    age_labels: list | None = None
    age_value_map: dict | None = None  # used when age_col is ALREADY encoded
    age_char_map: dict | None = None  # first-character fallback for messy brackets
    dedupe: bool = True


# ---------------------------------------------------------------------------
# Dataset configs
# ---------------------------------------------------------------------------
IBM_CONFIG = DatasetConfig(
    name="ibm",
    path="data/ibm_hr_attrition.csv",
    target_col="Attrition",
    positive_map={"Yes": 1, "No": 0},
    # EmployeeCount/StandardHours are constant, Over18 is constant,
    # EmployeeNumber is an administrative identifier.
    drop_cols=["EmployeeCount", "StandardHours", "Over18"],
    admin_id_cols=["EmployeeNumber"],
    sensitive_cols=["Gender", "Age_Group"],
    age_col="Age",
    age_bins=[17, 29, 39, 49, 100],
    age_labels=["18-29", "30-39", "40-49", "50+"],
)

# Saudi dataset: 1,191 rows, 35 columns, attrition encoded " Yes"/" No".
# Column names in the source workbook contain stray whitespace and non-breaking
# spaces; they are normalised on load (see _normalise_columns).
SAUDI_CONFIG = DatasetConfig(
    name="saudi",
    path="data/saudi_attrition.xlsx",
    target_col="Attrition",
    positive_map={
        1: 1,
        0: 0,
        "1": 1,
        "0": 0,
        "Yes": 1,
        "No": 0,
        "yes": 1,
        "no": 0,
        " Yes": 1,
        " No": 0,
    },
    drop_cols=[],
    # 'ID' is a row identifier in the Saudi workbook (11..1213) - never a predictor.
    admin_id_cols=["ID"],
    sensitive_cols=["Gender", "Age_Group"],
    age_col="Age",
    age_value_map={
        0: "21-30",
        1: "31-40",
        2: "41-50",
        "0": "21-30",
        "1": "31-40",
        "2": "41-50",
    },
    # Source file stores text brackets ("21 to 30", "31 to 40", "41 to 50",
    # "51 to 60"), so a first-character fallback keeps Age_Group populated.
    age_char_map={
        "2": "21-30",
        "3": "31-40",
        "4": "41-50",
        "5": "51-60",
    },
    # DE-DUPLICATION DELIBERATELY DISABLED.
    # The Saudi workbook contains two distinct respondents (different `ID`
    # values, rows 257 and 263) who gave identical answers to all 33 survey
    # items. They are separate employees, so de-duplicating on the predictor
    # matrix would silently drop one observation and change the published
    # sample size (1,191 -> 1,190) and class counts (515 -> 514 attrition).
    # Both are retained; the duplicate count is still reported in the audit
    # and logged so the condition is documented rather than hidden.
    dedupe=False,
)

ACTIVE_CONFIGS = [IBM_CONFIG, SAUDI_CONFIG]


def out_dir(cfg: DatasetConfig, base: str = "figures") -> str:
    d = os.path.join(base, cfg.name)
    os.makedirs(d, exist_ok=True)
    return d


def results_dir(cfg: DatasetConfig, base: str = "results") -> str:
    d = os.path.join(base, cfg.name)
    os.makedirs(d, exist_ok=True)
    return d


def global_results_dir(base: str = "results") -> str:
    os.makedirs(base, exist_ok=True)
    return base


def _densify(arr):
    return arr.toarray() if hasattr(arr, "toarray") else arr


def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip stray whitespace / non-breaking spaces from column names."""
    df = df.copy()
    df.columns = [str(c).replace("\xa0", " ").strip() for c in df.columns]
    return df


def normalise_name(name: str) -> str:
    """Normalise a raw column name so it can be matched against config entries."""
    return str(name).replace("\xa0", " ").strip()


def is_admin_identifier(col: str, cfg: DatasetConfig) -> bool:
    """True if `col` is an administrative identifier or an explicit drop column."""
    if col in cfg.admin_id_cols or col in cfg.drop_cols:
        return True
    return normalise_name(col).lower() in ADMIN_ID_PATTERNS


def load_and_clean(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.Series, list, list, dict]:
    """
    Load, clean and return (X, y, cat_cols, num_cols, audit).

    `X` contains predictors + fairness attribute columns only. Administrative
    identifiers are reported inside `audit` for tracing but are NOT part of X.
    """
    if not os.path.exists(cfg.path):
        raise FileNotFoundError(
            f"[{cfg.name}] Dataset not found: {cfg.path}\n"
            "Place the file under data/ or update DatasetConfig.path."
        )

    df = _normalise_columns(_read_table(cfg.path))
    raw_n_rows, raw_n_cols = df.shape
    print(
        f"[{cfg.name}] [3.2] Loaded {raw_n_rows} rows, {raw_n_cols} columns "
        f"from {cfg.path}"
    )

    if cfg.target_col not in df.columns:
        raise KeyError(
            f"[{cfg.name}] target_col '{cfg.target_col}' not found in "
            f"{list(df.columns)}. Fix DatasetConfig.target_col."
        )

    # --- target ---------------------------------------------------------
    raw_target = df[cfg.target_col]
    if pd.api.types.is_string_dtype(raw_target) or raw_target.dtype == object:
        raw_target = raw_target.astype(str).str.strip()

    y = raw_target.map(cfg.positive_map)
    if y.isnull().any():
        uncovered = df[cfg.target_col][y.isnull()].unique()
        raise ValueError(
            f"[{cfg.name}] positive_map did not cover all values of "
            f"'{cfg.target_col}': {uncovered}. Update DatasetConfig.positive_map."
        )
    y = y.astype(int)

    X = df.drop(columns=[cfg.target_col])

    # --- administrative identifiers ------------------------------------
    admin_present = [c for c in X.columns if is_admin_identifier(c, cfg)]
    if admin_present:
        print(
            f"[{cfg.name}] [3.2] Excluded administrative/non-predictive fields: "
            f"{admin_present}"
        )
    X = X.drop(columns=admin_present)

    # --- fairness age bands --------------------------------------------
    if cfg.age_col and cfg.age_col in X.columns:
        if cfg.age_value_map is not None:
            mapped = X[cfg.age_col].map(cfg.age_value_map)
            if cfg.age_char_map is not None:
                fallback = (
                    X[cfg.age_col]
                    .astype(str)
                    .str.strip()
                    .str[0]
                    .map(cfg.age_char_map)
                )
                mapped = mapped.fillna(fallback)
            unmapped = mapped.isnull()
            if unmapped.any():
                print(
                    f"[{cfg.name}] [3.2] WARNING: could not derive Age_Group for "
                    f"{int(unmapped.sum())}/{len(mapped)} rows; raw values "
                    f"{sorted(X.loc[unmapped, cfg.age_col].astype(str).unique())}"
                )
            X["Age_Group"] = mapped
        elif cfg.age_bins is not None:
            age_numeric = pd.to_numeric(X[cfg.age_col], errors="coerce")
            unmapped = age_numeric.isnull()
            if unmapped.any():
                print(
                    f"[{cfg.name}] [3.2] WARNING: {int(unmapped.sum())} non-numeric "
                    f"'{cfg.age_col}' values cannot be binned into Age_Group."
                )
            X["Age_Group"] = pd.cut(
                age_numeric, bins=cfg.age_bins, labels=cfg.age_labels
            )

    # --- duplicates -----------------------------------------------------
    n_dupes = int(X.duplicated().sum())
    n_missing = int(X.isnull().sum().sum())
    print(f"[{cfg.name}] [3.2] Duplicate rows: {n_dupes}, missing cells: {n_missing}")
    if cfg.dedupe and n_dupes:
        keep_index = X.drop_duplicates().index
        X = X.loc[keep_index]
        y = y.loc[keep_index]

    # --- column typing --------------------------------------------------
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    # Age_Group is a fairness attribute, never a predictor.
    predictor_cols = [c for c in X.columns if c not in NON_PREDICTIVE_COLS]

    audit = {
        "dataset": cfg.name,
        "path": cfg.path,
        "raw_rows": int(raw_n_rows),
        "raw_columns": int(raw_n_cols),
        "rows_after_cleaning": int(len(X)),
        "duplicate_rows_removed": n_dupes,
        "missing_cells": n_missing,
        "target_col": cfg.target_col,
        "attrition_count": int((y == 1).sum()),
        "non_attrition_count": int((y == 0).sum()),
        "attrition_pct": float(100.0 * y.mean()),
        "n_predictors": int(len(predictor_cols)),
        "predictors": predictor_cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "excluded_admin_or_dropped": admin_present,
        "sensitive_cols": [c for c in cfg.sensitive_cols if c in X.columns],
    }
    print(
        f"[{cfg.name}] [3.2] Predictors after exclusion: {len(predictor_cols)} "
        f"(numeric={len(num_cols)}, categorical={len(cat_cols)})"
    )
    print(f"[{cfg.name}] [3.2] Attrition base rate: {y.mean():.1%}")
    return X, y, cat_cols, num_cols, audit


def predictor_columns(cat_cols, num_cols) -> tuple[list, list]:
    """Remove fairness-only columns from the predictor lists."""
    cat = [c for c in cat_cols if c not in NON_PREDICTIVE_COLS]
    num = [c for c in num_cols if c not in NON_PREDICTIVE_COLS]
    return cat, num


def build_preprocessor(cat_cols, num_cols, scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer. Safely skips empty column lists."""
    transformers = []

    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(("cat", ohe, cat_cols))

    if num_cols:
        if scale_numeric:
            transformers.append(("num", StandardScaler(), num_cols))
        else:
            transformers.append(("num", "passthrough", num_cols))

    if not transformers:
        # Fallback: pass everything through (should not happen with real data)
        return ColumnTransformer(
            [("pass", "passthrough", num_cols or cat_cols)],
            remainder="passthrough",
        )

    return ColumnTransformer(transformers, remainder="drop")


def transformed_feature_names(
    preprocessor: ColumnTransformer, cat_cols, num_cols
) -> list[str]:
    """
    Canonical ordered feature namespace AFTER preprocessing.

    Order matches ColumnTransformer.transform output exactly: categorical
    one-hot columns first (in `cat_cols` order, then encoder category order),
    followed by numeric columns (in `num_cols` order).
    """
    names: list[str] = []
    for tname, transformer, cols in preprocessor.transformers_:
        if tname == "remainder" or transformer == "drop":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            try:
                names.extend(list(transformer.get_feature_names_out(cols)))
            except Exception:  # pragma: no cover - defensive
                names.extend([f"{tname}__{c}" for c in cols])
        else:
            names.extend(list(cols))
    return names