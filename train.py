from __future__ import annotations

import json
from pathlib import Path

from pipelines.training_pipeline import run_training


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    metrics = run_training(base_dir)
    output_dir = base_dir / "artifacts"
    print("Training complete.")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to: {output_dir / 'model.joblib'}")
    print(f"Saved metrics to: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
