import json
from pathlib import Path

import joblib
import pandas as pd


def _resolve_model_path(base_dir: Path) -> Path:
    artifacts = base_dir / "artifacts"
    candidates = [artifacts / "model.joblib", artifacts / "zenml_model.joblib"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No model artifact found. Expected model.joblib or zenml_model.joblib.")


def predict_transactions(base_dir: Path, input_df: pd.DataFrame) -> pd.DataFrame:
    model_path = _resolve_model_path(base_dir)
    threshold_path = base_dir / "artifacts" / "threshold_report.json"

    model = joblib.load(model_path)
    threshold_report = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_report["recommended_threshold"])

    fraud_scores = model.predict_proba(input_df)[:, 1]
    fraud_pred = (fraud_scores >= threshold).astype(int)

    result = input_df.copy()
    result["fraud_score"] = fraud_scores
    result["fraud_prediction"] = fraud_pred
    result["decision_threshold"] = threshold
    return result
