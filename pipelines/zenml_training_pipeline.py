import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from zenml import pipeline, step

from core.evaluation import compute_metrics
from core.preprocessing import build_preprocessor
from steps.load_data import load_data


@step
def train_and_evaluate_step(data_path: str, target_col: str = "is_fraud") -> dict:
    df = load_data(Path(data_path), target_col=target_col)
    y = df[target_col]
    x = df.drop(columns=[target_col])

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

    project_root = Path(__file__).resolve().parents[1]
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "zenml_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(model, artifacts_dir / "zenml_model.joblib")
    joblib.dump(model, artifacts_dir / "model.joblib")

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
    (artifacts_dir / "reference_profile.json").write_text(
        json.dumps(reference_profile, indent=2), encoding="utf-8"
    )
    return metrics


@pipeline
def fraud_training_pipeline(data_path: str, target_col: str = "is_fraud") -> dict:
    return train_and_evaluate_step(data_path=data_path, target_col=target_col)
