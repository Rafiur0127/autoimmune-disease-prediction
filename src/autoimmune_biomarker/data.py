from __future__ import annotations

from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and return a pandas DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names while preserving biomarker meaning."""
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    return out


def drop_identifier_columns(df: pd.DataFrame, id_columns: Iterable[str] = ("Patient_ID", "patient_id", "id", "ID")) -> pd.DataFrame:
    out = df.copy()
    cols = [c for c in id_columns if c in out.columns]
    if cols:
        out = out.drop(columns=cols)
    return out


def extract_target(df: pd.DataFrame, target_column: str = "Diagnosis") -> tuple[pd.DataFrame, pd.Series]:
    """Return X, y from either a single target column or Diagnosis_* one-hot columns.

    The original notebooks sometimes one-hot encoded the target before modeling.
    This helper keeps the modeling code explicit and less error-prone.
    """
    if target_column in df.columns:
        y = df[target_column].astype(str)
        X = df.drop(columns=[target_column])
        return X, y

    diagnosis_cols = [c for c in df.columns if c.startswith(f"{target_column}_")]
    if diagnosis_cols:
        arr = df[diagnosis_cols].to_numpy()
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError("No usable one-hot diagnosis columns found.")
        labels = []
        for row in arr:
            idx = int(np.argmax(row))
            labels.append(diagnosis_cols[idx].replace(f"{target_column}_", "", 1))
        X = df.drop(columns=diagnosis_cols)
        y = pd.Series(labels, index=df.index, name=target_column)
        return X, y

    raise ValueError(
        f"Target column '{target_column}' was not found. Expected either '{target_column}' or one-hot columns like '{target_column}_SLE'."
    )


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical columns for tabular preprocessing."""
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols
