import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def evaluate_thresholds(base_dir: Path, target_col: str = "is_fraud") -> dict:
    data_path = base_dir / "credit_card_fraud_dataset.csv"
    model_path = base_dir / "artifacts" / "model.joblib"
    output_path = base_dir / "artifacts" / "threshold_report.json"

    df = pd.read_csv(data_path)
    y = df[target_col]
    x = df.drop(columns=[target_col])

    x_temp, _, y_temp, _ = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    _, x_val, _, y_val = train_test_split(
        x_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    model = joblib.load(model_path)
    y_proba = model.predict_proba(x_val)[:, 1]

    thresholds = [i / 100 for i in range(10, 100, 5)]
    rows = []
    best = None

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

        row = {
            "threshold": t,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
        rows.append(row)

        if best is None:
            best = row
        else:
            if row["precision"] > best["precision"] or (
                row["precision"] == best["precision"] and row["recall"] > best["recall"]
            ):
                best = row

    report = {
        "selection_policy": "maximize precision, break ties with higher recall",
        "selection_dataset": "validation_split_from_training_data",
        "recommended_threshold": best["threshold"],
        "recommended_metrics": best,
        "all_thresholds": rows,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
