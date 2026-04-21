# Credit Card Fraud Detection

This repository documents and implements an end-to-end fraud detection workflow, from business problem framing to local MLOps pipelines with training, inference, and drift monitoring.

## What We Built
- Binary classification system for `is_fraud` (`1` = fraud, `0` = non-fraud)
- Precision-first evaluation strategy (with Recall and PR-AUC guardrails)
- Reproducible local artifacts and run outputs in `artifacts/`
- ZenML-based training, inference, and drift pipeline scripts

## Step-by-Step Project Journey

### Phase 1: Problem Framing
We started by defining the business and ML objective in `problem_statement.md`.

What we decided:
- **Business goal**: flag suspicious card transactions before approval
- **Problem type**: supervised binary classification
- **Target column**: `is_fraud`
- **Primary metric**: Precision (to reduce costly false positives)
- **Guardrails**: Recall and PR-AUC

### Phase 2: Architecture Design
Next, we designed the end-to-end MLOps architecture in `architecture.md`.

The lifecycle includes:
1. Data ingestion
2. Data validation
3. Feature engineering
4. Model training
5. Model evaluation
6. Registry/versioning
7. Deployment path
8. Monitoring and drift checks
9. Retraining trigger strategy

### Phase 3: Baseline Local Training
We implemented baseline model training in `train.py` via `pipelines/training_pipeline.py`.

What happens:
- Reads `credit_card_fraud_dataset.csv`
- Builds preprocessing for numeric + categorical features
- Trains Logistic Regression (`class_weight="balanced"`)
- Computes classification metrics
- Saves model + metrics + reference profile

Main outputs:
- `artifacts/model.joblib`
- `artifacts/metrics.json`
- `artifacts/reference_profile.json`

### Phase 4: Data Understanding (EDA)
We added EDA report generation using `run_eda.py` and `steps/eda_report.py`.

Output:
- `artifacts/eda_report.json`

### Phase 5: Threshold Tuning
We implemented decision threshold analysis in `run_evaluation.py` and `steps/evaluate_thresholds.py`.

Purpose:
- Evaluate threshold options on a validation split
- Select a recommended fraud cutoff

Output:
- `artifacts/threshold_report.json`

### Phase 6: Inference Flow
We built prediction flow in `run_inference.py` and `core/inference.py`.

What happens:
- Loads trained model
- Uses threshold report when available
- Produces fraud score + fraud prediction

Output:
- `artifacts/inference_output.json`

### Phase 7: ZenML Pipelines
We then mirrored core flow with ZenML pipeline entrypoints:
- `run_zenml_pipeline.py` (training)
- `run_zenml_inference_pipeline.py` (inference)
- `run_zenml_drift_pipeline.py` (drift)

ZenML-related outputs:
- `artifacts/zenml_model.joblib`
- `artifacts/zenml_metrics.json`
- `artifacts/zenml_inference_output.csv`
- `artifacts/drift_report.json`

### Phase 8: Quality Checks
We added unit tests in `tests/test_core.py` for:
- Validation behavior
- Preprocessor construction
- Threshold usage in inference
- Fallback model loading logic
- Drift report behavior

---

## Project Structure
```text
credit_caard_fraud_detection/
├── core/
├── steps/
├── pipelines/
├── tests/
├── artifacts/                    # generated at runtime
├── credit_card_fraud_dataset.csv
├── problem_statement.md
├── architecture.md
├── train.py
├── run_eda.py
├── run_evaluation.py
├── run_inference.py
├── run_zenml_pipeline.py
├── run_zenml_inference_pipeline.py
└── run_zenml_drift_pipeline.py
```

## How To Run

### Option A: Use existing local environment (recommended for this project)
From PowerShell:

```powershell
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/train.py
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_eda.py
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_evaluation.py
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_inference.py
```

Then run ZenML pipeline scripts:

```powershell
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_zenml_pipeline.py
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_zenml_inference_pipeline.py
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe D:/mlops/credit_caard_fraud_detection/run_zenml_drift_pipeline.py
```

Run tests:

```powershell
D:/mlops/credit_caard_fraud_detection/.venv-zenml-local/Scripts/python.exe -m unittest discover -s D:/mlops/credit_caard_fraud_detection/tests -p "test_*.py"
```

### Option B: Run from project root (if your active Python environment already has dependencies)

```powershell
cd D:/mlops/credit_caard_fraud_detection
python train.py
python run_eda.py
python run_evaluation.py
python run_inference.py
python run_zenml_pipeline.py
python run_zenml_inference_pipeline.py
python run_zenml_drift_pipeline.py
python -m unittest discover -s tests -p "test_*.py"
```

## Artifacts You Should See
After running all phases, check `artifacts/` for:
- `model.joblib`
- `metrics.json`
- `reference_profile.json`
- `eda_report.json`
- `threshold_report.json`
- `inference_output.json`
- `zenml_model.joblib`
- `zenml_metrics.json`
- `zenml_inference_output.csv`
- `drift_report.json`

## Current Scope and Next Steps
Current implementation is local-first and reproducible. Planned next expansion:
- Real-time API serving endpoint for online scoring
- CI/CD automation for build-test-deploy
- Production alert integrations and stricter promotion gates
