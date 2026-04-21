import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.inference import predict_transactions
from core.preprocessing import build_preprocessor
from steps.drift_report import generate_drift_report
from steps.evaluate_thresholds import evaluate_thresholds
from core.validation import validate_dataset


class DummyModel:
    def predict_proba(self, df: pd.DataFrame):
        n = len(df)
        probs = []
        for i in range(n):
            score = 0.9 if i % 2 == 0 else 0.05
            probs.append([1 - score, score])
        return np.array(probs)


class CoreTests(unittest.TestCase):
    def test_validate_dataset_requires_target(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        with self.assertRaises(ValueError):
            validate_dataset(df, target_col="is_fraud")

    def test_build_preprocessor_returns_transformer(self):
        pre = build_preprocessor(
            numeric_cols=["amount_usd"],
            categorical_cols=["merchant_category"],
        )
        self.assertIsNotNone(pre)

    def test_predict_transactions_uses_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            artifacts = base / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)

            model_path = artifacts / "model.joblib"
            threshold_path = artifacts / "threshold_report.json"

            joblib.dump(DummyModel(), model_path)
            threshold_path.write_text(
                json.dumps({"recommended_threshold": 0.5}),
                encoding="utf-8",
            )

            input_df = pd.DataFrame(
                {
                    "transaction_id": ["t1", "t2", "t3"],
                    "amount_usd": [10.0, 20.0, 30.0],
                }
            )
            out = predict_transactions(base_dir=base, input_df=input_df)

            self.assertIn("fraud_score", out.columns)
            self.assertIn("fraud_prediction", out.columns)
            self.assertEqual(out["fraud_prediction"].tolist(), [1, 0, 1])

    def test_predict_transactions_falls_back_to_zenml_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            artifacts = base / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)

            joblib.dump(DummyModel(), artifacts / "zenml_model.joblib")
            (artifacts / "threshold_report.json").write_text(
                json.dumps({"recommended_threshold": 0.5}),
                encoding="utf-8",
            )

            input_df = pd.DataFrame({"transaction_id": ["t1"], "amount_usd": [10.0]})
            out = predict_transactions(base_dir=base, input_df=input_df)
            self.assertEqual(int(out["fraud_prediction"].iloc[0]), 1)

    def test_threshold_selection_uses_validation_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            artifacts = base / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)

            rows = 100
            df = pd.DataFrame(
                {
                    "amount_usd": np.random.RandomState(42).rand(rows) * 100.0,
                    "is_fraud": [0] * 90 + [1] * 10,
                }
            )
            df.to_csv(base / "credit_card_fraud_dataset.csv", index=False)
            joblib.dump(DummyModel(), artifacts / "model.joblib")

            report = evaluate_thresholds(base_dir=base)
            self.assertEqual(report["selection_dataset"], "validation_split_from_training_data")

    def test_drift_report_uses_reference_profile_and_current_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            artifacts = base / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)

            reference = {
                "numeric_feature_stats": {
                    "amount_usd": {"mean": 100.0, "std": 10.0},
                },
                "row_count": 1000,
            }
            (artifacts / "reference_profile.json").write_text(json.dumps(reference), encoding="utf-8")
            pd.DataFrame({"amount_usd": [300.0, 320.0, 310.0]}).to_csv(
                artifacts / "zenml_inference_output.csv", index=False
            )

            report = generate_drift_report(base_dir=base, drift_threshold=2.5)
            self.assertGreaterEqual(report["drifted_feature_count"], 1)


if __name__ == "__main__":
    unittest.main()
