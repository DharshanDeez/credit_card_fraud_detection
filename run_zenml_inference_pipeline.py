from pathlib import Path

from pipelines.zenml_inference_pipeline import fraud_inference_pipeline


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = str(base_dir / "credit_card_fraud_dataset.csv")
    fraud_inference_pipeline(data_path=data_path, sample_size=20)
    print("ZenML inference pipeline execution finished.")
    print(f"Saved CSV output to: {base_dir / 'artifacts' / 'zenml_inference_output.csv'}")


if __name__ == "__main__":
    main()
