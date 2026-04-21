from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def generate_eda_report(base_dir: Path, target_col: str = "is_fraud") -> dict:
    data_path = base_dir / "credit_card_fraud_dataset.csv"
    output_dir = base_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    row_count = len(df)
    col_count = len(df.columns)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    fraud_rate = float(df[target_col].mean())
    class_counts = df[target_col].value_counts(dropna=False).to_dict()

    null_counts = df.isnull().sum().sort_values(ascending=False)
    top_nulls = {str(k): int(v) for k, v in null_counts.head(10).items() if int(v) > 0}

    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    numeric_summary = {}
    if numeric_cols:
        desc = df[numeric_cols].describe().transpose().fillna(0.0)
        for col in desc.index[:10]:
            numeric_summary[col] = {
                "mean": float(desc.loc[col, "mean"]) if "mean" in desc.columns else 0.0,
                "std": float(desc.loc[col, "std"]) if "std" in desc.columns else 0.0,
                "min": float(desc.loc[col, "min"]) if "min" in desc.columns else 0.0,
                "max": float(desc.loc[col, "max"]) if "max" in desc.columns else 0.0,
            }

    report = {
        "rows": row_count,
        "columns": col_count,
        "target_column": target_col,
        "fraud_rate": fraud_rate,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
        "top_null_columns": top_nulls,
        "numeric_summary_sample": numeric_summary,
    }

    (output_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
