import json
from pathlib import Path

import pandas as pd


def generate_drift_report(
    base_dir: Path,
    drift_threshold: float = 2.5,
    current_data_path: Path | None = None,
) -> dict:
    output_path = base_dir / "artifacts" / "drift_report.json"
    reference_path = base_dir / "artifacts" / "reference_profile.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if current_data_path is None:
        current_data_path = base_dir / "artifacts" / "zenml_inference_output.csv"

    reference_profile = json.loads(reference_path.read_text(encoding="utf-8"))
    current_df = pd.read_csv(current_data_path)
    numeric_cols = list(reference_profile.get("numeric_feature_stats", {}).keys())

    feature_drift = []
    for col in numeric_cols:
        if col not in current_df.columns:
            continue
        ref_mean = float(reference_profile["numeric_feature_stats"][col]["mean"])
        ref_std = float(reference_profile["numeric_feature_stats"][col]["std"])
        cur_mean = float(current_df[col].mean())
        z_score_shift = abs(cur_mean - ref_mean) / ref_std
        feature_drift.append(
            {
                "feature": col,
                "reference_mean": ref_mean,
                "current_mean": cur_mean,
                "z_score_shift": float(z_score_shift),
                "drifted": bool(z_score_shift >= drift_threshold),
            }
        )

    drifted_features = [row for row in feature_drift if row["drifted"]]
    report = {
        "reference_rows": int(reference_profile.get("row_count", 0)),
        "current_rows": int(len(current_df)),
        "drift_threshold": drift_threshold,
        "drift_metric": "z_score_shift_of_feature_mean",
        "current_data_source": str(current_data_path),
        "drifted_feature_count": int(len(drifted_features)),
        "drifted_features": drifted_features,
        "all_features": feature_drift,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
