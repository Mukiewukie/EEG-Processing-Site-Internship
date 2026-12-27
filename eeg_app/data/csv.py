"""CSV loading and basic input validation."""

import io
from typing import Any

import pandas as pd
import numpy as np


def bytes_to_df(uploaded_file: Any) -> pd.DataFrame:
    """Read an uploaded comma- or tab-delimited file as a DataFrame."""
    uploaded_file.seek(0)
    content = uploaded_file.read()
    text = None
    for encoding in ("utf-8", "latin-1"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    delimiter = "\t" if text.count("\t") > text.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=delimiter)


def validate_feature_table(data: pd.DataFrame) -> None:
    """Raise a readable error unless the table has numeric features and labels."""
    if data.empty:
        raise ValueError("The input file has no rows.")
    if "label" not in data.columns:
        raise ValueError("The input table must contain a column named 'label'.")
    if data.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    feature_columns = data.drop(columns=["label"])
    if feature_columns.empty:
        raise ValueError("Add at least one numeric feature column beside 'label'.")
    try:
        numeric = feature_columns.astype("float32")
    except (TypeError, ValueError) as exc:
        raise ValueError("All feature columns must contain numeric values.") from exc
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Feature columns contain missing or non-finite values.")
    if data["label"].isna().any():
        raise ValueError("The 'label' column contains missing values.")
    if data["label"].nunique() < 2:
        raise ValueError("At least two label classes are required.")


def ensure_label_column(data: pd.DataFrame) -> bool:
    return "label" in data.columns


def summarize_class_distribution(labels: pd.Series) -> pd.Series:
    return labels.value_counts().sort_index()
