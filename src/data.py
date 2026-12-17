"""Dataset acquisition and cleaning for the UCI Automobile data set."""
from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MISSING_TOKEN,
    RAW_COLUMNS,
    RAW_DATA_PATH,
    TARGET,
    UCI_URL,
)


def download_dataset(dest: Path = RAW_DATA_PATH, url: str = UCI_URL) -> Path:
    """Download the raw UCI file and rewrite it with a header row.

    The upstream file is header-less and comma separated. We normalise it to a
    single CSV with the canonical column names so the rest of the pipeline can
    rely on a stable schema.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:
        text = resp.read().decode("utf-8")

    rows = [line.split(",") for line in text.splitlines() if line.strip()]
    with dest.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(RAW_COLUMNS)
        writer.writerows(rows)
    return dest


def ensure_dataset(path: Path = RAW_DATA_PATH) -> Path:
    """Return the local dataset path, downloading it if it is missing."""
    if not path.exists():
        return download_dataset(path)
    return path


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, mapping the '?' marker to NaN and typing columns."""
    path = ensure_dataset(path)
    df = pd.read_csv(path, na_values=[MISSING_TOKEN])
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")

    # Categoricals stay as plain object columns: scikit-learn's imputers do not
    # handle pandas' nullable ``StringDtype`` (pd.NA) cleanly.
    for col in FEATURES:
        if col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype(object)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    return df


def load_clean(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the dataset and drop rows without a usable target price."""
    df = load_raw(path)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(float)
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into the feature matrix and target vector."""
    return df[FEATURES].copy(), df[TARGET].copy()
