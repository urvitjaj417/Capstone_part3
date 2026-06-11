# Part 3 — Churn Prediction Model & Model Card

## Overview
Trains a Random Forest churn classifier on the RFM modeling snapshot. Evaluates with ROC-AUC, PR-AUC, F1. Business threshold set to 0.40 for high recall.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python churn_model.py
```

## Outputs
- `model.pkl` — trained Random Forest (load with `joblib.load('model.pkl')`)
- `metrics.json` — all evaluation metrics
- `charts/model_evaluation.png` — ROC curves, feature importance, probability distribution
- `error_analysis.md` — 10 specific FP/FN customer examples with interpretation
- `model_card.md` — structured model card for non-technical stakeholders

## Model Performance (Test Set)
| Metric | Score |
|---|---|
| ROC-AUC | 0.885 |
| PR-AUC | 0.873 |
| F1 | 0.827 |
| Recall | 0.881 |
| Precision | 0.779 |

## Threshold
0.40 — chosen to maximise recall (missing churners is more costly than false alarms).

## Top Features
1. recency_days (34%)
2. last_visit_days_ago (21%)
3. monetary_180d (10%)
