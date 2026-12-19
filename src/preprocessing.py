"""Data cleaning utilities for freight rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw load records without fitting dataset-wide imputation statistics.

    - Parses ``date`` to datetime.
    - Converts invalid negative ``weight`` values and non-positive ``distance``
      values to ``NaN``
    - Strips surrounding whitespace from string categorical columns.
    """
    cleaned = df.copy()

    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    if "weight" in cleaned.columns:
        cleaned["weight"] = pd.to_numeric(cleaned["weight"], errors="coerce")
        cleaned.loc[cleaned["weight"] < 0, "weight"] = np.nan

    if "distance" in cleaned.columns:
        cleaned["distance"] = pd.to_numeric(cleaned["distance"], errors="coerce")
        cleaned.loc[cleaned["distance"] <= 0, "distance"] = np.nan

    if "market_index" in cleaned.columns:
        cleaned["market_index"] = pd.to_numeric(cleaned["market_index"], errors="coerce")

    for col in ("pickup", "delivery", "equipment"):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    return cleaned
