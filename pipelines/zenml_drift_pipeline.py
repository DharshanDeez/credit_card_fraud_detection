from pathlib import Path

from zenml import pipeline, step

from steps.drift_report import generate_drift_report


@step
def drift_detection_step(drift_threshold: float = 2.5, current_data_path: str | None = None) -> dict:
    base_dir = Path(__file__).resolve().parents[1]
    return generate_drift_report(
        base_dir=base_dir,
        drift_threshold=drift_threshold,
        current_data_path=Path(current_data_path) if current_data_path else None,
    )


@pipeline
def fraud_drift_pipeline(drift_threshold: float = 2.5, current_data_path: str | None = None) -> dict:
    return drift_detection_step(
        drift_threshold=drift_threshold,
        current_data_path=current_data_path,
    )
