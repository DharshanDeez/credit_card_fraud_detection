from __future__ import annotations

from pathlib import Path

from pipelines.zenml_training_pipeline import fraud_training_pipeline


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = str(base_dir / "credit_card_fraud_dataset.csv")
    fraud_training_pipeline(data_path=data_path, target_col="is_fraud")
    print("ZenML pipeline execution finished.")
    print(f"Local artifacts directory: {base_dir / 'artifacts'}")


if __name__ == "__main__":
    main()
