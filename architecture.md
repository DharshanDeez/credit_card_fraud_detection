# Architecture: Real-Time Credit Card Fraud Detection

## MLOps Pipeline Overview
This system uses a staged MLOps lifecycle:
1. Data ingestion
2. Data validation
3. Feature engineering
4. Model training
5. Model evaluation
6. Model versioning and registry
7. Deployment
8. Monitoring
9. Drift detection
10. Retraining trigger

The MVP implements local, reproducible pipelines first, then extends to real-time serving.

## Data Plan
- **Ingestion**: File-based simulation using `credit_card_fraud_dataset.csv`
- **Data versioning**: Dataset reference + run metadata tracked per training run
- **Validation**: Schema checks, null checks, and type validation in pipeline
- **Storage**: Local artifacts under project directory

## Feature Engineering Plan
- **Numeric features**: Median imputation + standard scaling
- **Categorical features**: Most-frequent imputation + one-hot encoding
- **Skew prevention**: Preprocessing and model are bundled in one sklearn `Pipeline`
- **Feature store**: Not required for MVP

## Training & Evaluation Plan
- **Baseline model**: Logistic Regression with class balancing
- **Candidate follow-up models**: Tree-based boosting models if needed
- **Split strategy**: Stratified train/test split
- **Primary metric**: Precision
- **Guardrails**: Recall and PR-AUC
- **Baseline policy**: Compare against naive majority-class baseline first

## Deployment Plan
- **MVP deployment**: Batch/file simulation for quality validation
- **Target deployment**: Real-time API inference service
- **Promotion workflow**: Staging -> Production with metric gates
- **Rollback**: Revert to prior model artifact if degradation is detected

## Monitoring & Drift Plan
- **Track**: Precision, Recall, PR-AUC (when labels arrive), score distribution, feature drift
- **Alerts**: Trigger on precision degradation and major drift events
- **Retraining**: Weekly schedule or early trigger from drift/performance breach
- **Incident response**: Fallback to last stable model for severe degradation

## Versioning & Governance
- **Versioning data per model**: Metrics, params, dataset reference, and timestamp
- **Stages**: `dev` -> `staging` -> `production`
- **Promotion gates**: Precision threshold + guardrail checks
- **Auditability**: Keep artifact path and run metadata for reproducibility and rollback

## ZenML Stack Specification
- **Orchestrator**: Local
- **Artifact Store**: Local filesystem
- **Experiment Tracker**: MLflow
- **Data Validator**: In-pipeline validation
- **Model Registry**: MLflow Model Registry
- **Deployer**: Deferred for MVP
- **Alerter**: Deferred for MVP
- **Step Operator**: None

## Pipeline Decomposition
- **Training pipeline**: Ingest -> Validate -> Preprocess -> Train -> Evaluate -> Register
- **Inference pipeline**: Load model -> Transform input -> Predict -> Return score/label
- **Monitoring pipeline**: Aggregate metrics -> Detect drift -> Trigger alerts/retraining

## Project Structure
```
credit_caard_fraud_detection/
├── core/
├── steps/
├── pipelines/
├── artifacts/
├── tests/
├── credit_card_fraud_dataset.csv
├── problem_statement.md
└── architecture.md
```

## MVP Scope
- Build and validate the local training/evaluation pipeline
- Persist model + metrics artifacts
- Prepare deployment-ready interfaces for real-time inference

## Deferred Components
- Full online serving infrastructure
- Production alert integrations (Slack/PagerDuty)
- Advanced model governance workflow automation
