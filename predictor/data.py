"""Loading, cleaning and feature engineering for the AI4I 2020 dataset."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from predictor import config as C

# Raw header (lower-case, only letters/digits) -> internal column name.
# Handles both the UCI CSV and the Kaggle mirror, which use the same headers
# apart from small differences such as "UDI" vs "UID".
_HEADER_MAP = {
    "udi": "udi",
    "uid": "udi",
    "productid": "product_id",
    "type": C.TYPE,
    "airtemperaturek": C.AIR_TEMP,
    "processtemperaturek": C.PROCESS_TEMP,
    "rotationalspeedrpm": C.ROT_SPEED,
    "torquenm": C.TORQUE,
    "toolwearmin": C.TOOL_WEAR,
    "machinefailure": C.TARGET,
    "twf": "TWF",
    "hdf": "HDF",
    "pwf": "PWF",
    "osf": "OSF",
    "rnf": "RNF",
}


def _simplify(header: str) -> str:
    return re.sub(r"[^a-z0-9]", "", header.lower())


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw CSV headers to the snake_case names used in this project."""
    renamed = {col: _HEADER_MAP.get(_simplify(col), col) for col in df.columns}
    return df.rename(columns=renamed)


def load_raw(path: str | Path = C.DATA_PATH) -> pd.DataFrame:
    """Read the CSV, normalise column names and validate the schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first "
            "(or see data/README.md for manual download)."
        )
    df = normalise_columns(pd.read_csv(path))

    required = [C.TYPE, *C.SENSOR_COLUMNS, C.TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    df[C.TYPE] = df[C.TYPE].astype(str).str.strip().str.upper()
    unknown = set(df[C.TYPE]) - set(C.MACHINE_TYPES)
    if unknown:
        raise ValueError(f"Unexpected machine types in data: {sorted(unknown)}")

    before = len(df)
    df = df.dropna(subset=required).drop_duplicates()
    if len(df) < before:
        print(f"[data] dropped {before - len(df)} rows with missing values / duplicates")

    df[C.TARGET] = df[C.TARGET].astype(int)
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated features.

    * temp_diff_k   - process minus air temperature. A small gap means the
                      machine is struggling to get rid of heat.
    * power_w       - mechanical power = torque x angular velocity (rad/s).
    * strain_min_nm - tool wear x torque: a worn tool under high load is
                      likely to break (overstrain).
    """
    out = df.copy()
    out[C.TEMP_DIFF] = out[C.PROCESS_TEMP] - out[C.AIR_TEMP]
    out[C.POWER] = out[C.TORQUE] * out[C.ROT_SPEED] * 2 * math.pi / 60
    out[C.STRAIN] = out[C.TOOL_WEAR] * out[C.TORQUE]
    return out


def feature_columns(use_engineered: bool = True) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) used as model inputs."""
    numeric = list(C.SENSOR_COLUMNS)
    if use_engineered:
        numeric += C.ENGINEERED_COLUMNS
    return numeric, [C.TYPE]


def split_features_target(df: pd.DataFrame, use_engineered: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Build X and y. IDs and failure-mode flags are deliberately excluded (leakage)."""
    df = add_features(df)
    numeric, categorical = feature_columns(use_engineered)
    return df[numeric + categorical], df[C.TARGET]
