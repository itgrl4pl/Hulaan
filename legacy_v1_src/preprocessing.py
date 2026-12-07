"""
Dataset configuration, loading, cleaning, and preprocessor construction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class DatasetConfig:
    name: str  # short id used in filenames, e.g. "ibm"
    path: str
    target_col: str
    positive_map: dict  # maps raw target values -> {0,1}
    drop_cols: list[str] = field(default_factory=list)
    sensitive_cols: list[str] = field(default_factory=lambda: ["Gender"])
    age_col: str | None = "Age"  # set None if no Age column
    age_bins: list | None = None  # used when age_col holds RAW years
    age_labels: list | None = None
    age_value_map: dict | None = None  # used when age_col is ALREADY an
    # encoded bracket (e.g. Saudi data: 0/1/2 -> "21-30"/"31-40"/"41+")
    age_char_map: dict | None = None  # first-character fallback for messy
    # age brackets that age_value_map misses (e.g. "31 to 40" -> "3" -> "31-40")
    dedupe: bool = True


# ---------------------------------------------------------------------------
# Default configs (update SAUDI path/columns to match your local file)
# ---------------------------------------------------------------------------
IBM_CONFIG = DatasetConfig(
    name="ibm",
    path="data/ibm_hr_attrition.csv",
    target_col="Attrition",
    positive_map={"Yes": 1, "No": 0},
    drop_cols=["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"],
    sensitive_cols=["Gender", "Age_Group"],
    age_col="Age",
    age_bins=[17, 29, 39, 49, 100],
    age_labels=["18-29", "30-39", "40-49", "50+"],
)

# Saudi dataset variants may encode Attrition as 0/1 OR as "Yes"/"No"
# (sometimes with leading/trailing spaces). Map covers all of these.
SAUDI_CONFIG = DatasetConfig(
    name="saudi",
    path="data/saudi_attrition.xlsx",  # place file under data/ or update path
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
    sensitive_cols=["Gender", "Age_Group"],
    age_col="Age",
    age_value_map={
        0: "21-30",
        1: "31-40",
        2: "41+",
        "0": "21-30",
        "1": "31-40",
        "2": "41+",
    },
    # The local file stores text brackets ("21 to 30", "31 to 40", …), so a
    # first-character fallback keeps Age_Group populated whatever the encoding.
    age_char_map={
        "2": "21-30",
        "3": "31-40",
        "4": "41-50",
        "5": "51-60",
    },
)

ACTIVE_CONFIGS = [IBM_CONFIG, SAUDI_CONFIG]


def out_dir(cfg: DatasetConfig, base: str = "figures") -> str:
    d = f"{base}/{cfg.name}"
    os.makedirs(d, exist_ok=True)
    return d


def results_dir(cfg: DatasetConfig, base: str = "results") -> str:
    d = f"{base}/{cfg.name}"
    os.makedirs(d, exist_ok=True)
    return d


def _densify(arr):
    return arr.toarray() if hasattr(arr, "toarray") else arr


def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_and_clean(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.Series, list, list]:
    """Load, clean, and return X, y, cat_cols, num_cols."""
    if not os.path.exists(cfg.path):
        raise FileNotFoundError(
            f"[{cfg.name}] Dataset not found: {cfg.path}\n"
            "Place the file under data/ or update DatasetConfig.path."
        )

    df = _read_table(cfg.path)
    df.columns = [str(c).strip() for c in df.columns]
    print(
        f"[{cfg.name}] [3.2] Loaded {df.shape[0]} rows, {df.shape[1]} columns "
        f"from {cfg.path}"
    )

    drop_cols = [c for c in cfg.drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    if cfg.target_col not in df.columns:
        raise KeyError(
            f"[{cfg.name}] target_col '{cfg.target_col}' not found in "
            f"{list(df.columns)}. Fix DatasetConfig.target_col."
        )

    # Strip whitespace from string targets (e.g. Saudi file has " Yes" / " No")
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

    # Human-readable Age-band for fairness auditing
    if cfg.age_col and cfg.age_col in X.columns:
        if cfg.age_value_map is not None:
            # Try exact-match first; fall back to a first-character lookup so
            # text brackets ("31 to 40") still map to their encoded bracket.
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

    n_dupes = X.duplicated().sum()
    n_missing = X.isnull().sum().sum()
    print(f"[{cfg.name}] [3.2] Duplicate rows: {n_dupes}, missing cells: {n_missing}")
    if cfg.dedupe:
        X = X.drop_duplicates()
        y = y.loc[X.index]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    print(f"[{cfg.name}] [3.2] Attrition base rate: {y.mean():.1%}")
    return X, y, cat_cols, num_cols


def build_preprocessor(
    cat_cols, num_cols, scale_numeric: bool = True
) -> ColumnTransformer:
    """Build a ColumnTransformer. Safely skips empty column lists."""
    transformers = []

    if cat_cols:
        # sparse=False works on older sklearn; sparse_output=False on >=1.2
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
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