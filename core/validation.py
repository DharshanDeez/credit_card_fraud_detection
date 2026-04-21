from __future__ import annotations

import pandas as pd


def validate_dataset(df: pd.DataFrame, target_col: str) -> None:
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")
    if df.empty:
        raise ValueError("Input dataset is empty.")
