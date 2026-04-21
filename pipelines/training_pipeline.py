from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from core.evaluation import compute_metrics
from core.preprocessing import build_preprocessor
from steps.load_data import load_data


def run_training(base_dir: Path) -> dict:
    dataset_path = base_dir / "credit_card_fraud_dataset.csv"
    output_dir = base_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(dataset_path, target_col="is_fraud")
    y = df["is_fraud"]
    x = df.drop(columns=["is_fraud"])

    numeric_cols = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in x.columns if c not in numeric_cols]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1200, class_weight="balanced")),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_proba)
    metrics.update(
        {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "fraud_rate_train": float(y_train.mean()),
            "fraud_rate_test": float(y_test.mean()),
        }
    )

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    reference_path = output_dir / "reference_profile.json"
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    reference_profile = {
        "numeric_feature_stats": {},
        "row_count": int(len(x_train)),
    }
    for col in numeric_cols:
        std = float(x_train[col].std()) if float(x_train[col].std()) > 1e-8 else 1.0
        reference_profile["numeric_feature_stats"][col] = {
            "mean": float(x_train[col].mean()),
            "std": std,
        }
    reference_path.write_text(json.dumps(reference_profile, indent=2), encoding="utf-8")
    return metrics
