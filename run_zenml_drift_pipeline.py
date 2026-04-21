import json
from pathlib import Path

from pipelines.zenml_drift_pipeline import fraud_drift_pipeline


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    current_path = base_dir / "artifacts" / "zenml_inference_output.csv"
    fraud_drift_pipeline(
        drift_threshold=2.5,
        current_data_path=str(current_path),
    )
    report = json.loads((base_dir / "artifacts" / "drift_report.json").read_text(encoding="utf-8"))
    print("ZenML drift pipeline execution finished.")
    print(
        json.dumps(
            {
                "drifted_feature_count": report["drifted_feature_count"],
                "drift_threshold": report["drift_threshold"],
                "current_data_source": report["current_data_source"],
            },
            indent=2,
        )
    )
    print(f"Saved drift report to: {base_dir / 'artifacts' / 'drift_report.json'}")


if __name__ == "__main__":
    main()
