from __future__ import annotations

import json
from pathlib import Path

from steps.eda_report import generate_eda_report


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    report = generate_eda_report(base_dir=base_dir, target_col="is_fraud")
    print("EDA report generated.")
    print(json.dumps(report, indent=2))
    print(f"Saved report to: {base_dir / 'artifacts' / 'eda_report.json'}")


if __name__ == "__main__":
    main()
