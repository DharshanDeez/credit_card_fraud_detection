from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.validation import validate_dataset


def load_data(dataset_path: Path, target_col: str = "is_fraud") -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    validate_dataset(df, target_col=target_col)
    return df
