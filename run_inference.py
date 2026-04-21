import json
from pathlib import Path

import pandas as pd

from core.inference import predict_transactions


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "credit_card_fraud_dataset.csv"
    output_path = base_dir / "artifacts" / "inference_output.json"

    df = pd.read_csv(data_path)
    sample = df.drop(columns=["is_fraud"]).head(5)
    predictions = predict_transactions(base_dir=base_dir, input_df=sample)

    payload = json.loads(predictions.to_json(orient="records"))
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Inference run complete.")
    print(json.dumps(payload, indent=2))
    print(f"Saved inference output to: {output_path}")


if __name__ == "__main__":
    main()
