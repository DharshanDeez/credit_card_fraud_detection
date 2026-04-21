import json
from pathlib import Path

from steps.evaluate_thresholds import evaluate_thresholds


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    report = evaluate_thresholds(base_dir=base_dir, target_col="is_fraud")
    print("Threshold evaluation complete.")
    print(json.dumps(report["recommended_metrics"], indent=2))
    print(f"Recommended threshold: {report['recommended_threshold']}")
    print(f"Saved report to: {base_dir / 'artifacts' / 'threshold_report.json'}")


if __name__ == "__main__":
    main()
