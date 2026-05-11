"""Utility functions for the NLP text classification pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import pandas as pd


def clean_text(text: str) -> str:
    """Normalize text for a simple TF-IDF based classifier."""
    if not isinstance(text, str):
        return ""

    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a text classification dataset with text and label columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    required_columns = {"text", "label"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text_clean"] = df["text"].map(clean_text)
    df = df[df["text_clean"].str.len() > 0].copy()
    return df


def validate_dataset(df: pd.DataFrame) -> Tuple[int, int]:
    """Return row and class counts after basic validation."""
    if df.empty:
        raise ValueError("Dataset is empty after cleaning.")

    class_count = df["label"].nunique()
    if class_count < 2:
        raise ValueError("At least two classes are required for classification.")

    return len(df), class_count
