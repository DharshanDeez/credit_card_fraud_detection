# Problem Statement: Real-Time Credit Card Fraud Detection

## Business Context
Detect fraudulent card transactions in real time so suspicious payments can be flagged before approval, reducing fraud losses.

## ML Formulation
- **Problem type**: Binary classification
- **Target variable**: `is_fraud` (`1` = fraud, `0` = non-fraud)
- **Primary metric**: Precision — because false positives are the highest business cost
- **Guardrail metrics**: Recall, PR-AUC
- **Current baseline**: No existing baseline

## Data Summary
- **Rows**: ~50,000
- **Features**: Transaction, behavioral, and customer attributes (mixed numeric and categorical)
- **Label availability**: Yes, supervised labels are present in `is_fraud`
- **Known issues**: Class imbalance expected for fraud detection; exact ratio to be confirmed in EDA

## Constraints
- **Latency**: Real-time scoring path required
- **Interpretability**: Moderate interpretability preferred for fraud operations review
- **Regulatory**: No explicit compliance constraints provided yet

## Framework
- **Orchestration**: ZenML

## Success Criteria
A production-ready fraud model that prioritizes high precision for real-time decisions, with acceptable recall guardrails, tracked experiments, and a deployment path with monitoring hooks.
