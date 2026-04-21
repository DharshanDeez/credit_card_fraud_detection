from pathlib import Path

import pandas as pd
from zenml import pipeline, step

from core.inference import predict_transactions


@step
def batch_inference_step(data_path: str, sample_size: int = 20) -> str:
    project_root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(data_path)
    input_df = df.drop(columns=["is_fraud"]).head(sample_size)
    predictions = predict_transactions(base_dir=project_root, input_df=input_df)

    output_path = project_root / "artifacts" / "zenml_inference_output.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    return str(output_path)


@pipeline
def fraud_inference_pipeline(data_path: str, sample_size: int = 20) -> str:
    return batch_inference_step(data_path=data_path, sample_size=sample_size)
