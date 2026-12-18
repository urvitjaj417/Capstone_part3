"""
Part 3: Churn Prediction Model
Run: python churn_model.py
Trains baseline + RF model, saves model.pkl and metrics.json
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                              accuracy_score, confusion_matrix, average_precision_score,
                              RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.pipeline import Pipeline
import joblib, json, os, warnings
warnings.filterwarnings('ignore')

os.makedirs('charts', exist_ok=True)

def load(fn):
    from pathlib import Path
    path = Path(os.environ.get('CHURN_DATA_DIR', 'data')) / fn
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set CHURN_DATA_DIR to the snapshot directory.")
    return pd.read_csv(path)

rfm = load('rfm_modeling_snapshot.csv')

# ── Leakage Check ─────────────────────────────────────────────────────────────
# churn_next_60d and split are NOT features
FEATURE_COLS = [
    'recency_days','frequency_180d','monetary_180d','return_rate_180d',
    'avg_discount_pct_180d','avg_rating_180d','category_diversity_180d',
    'ticket_count_90d','negative_ticket_rate_90d','avg_resolution_hours_90d',
    'days_since_signup','sessions_30d','product_views_30d','cart_adds_30d',
    'wishlist_adds_30d','abandoned_carts_30d','email_opens_30d',
    'campaign_clicks_30d','last_visit_days_ago',
    'city_tier','age_group','acquisition_channel','loyalty_tier',
    'preferred_category','marketing_consent'
]
TARGET = 'churn_next_60d'

# ── Preprocessing ─────────────────────────────────────────────────────────────
df = rfm.copy()
df['loyalty_tier'] = df['loyalty_tier'].fillna('Not Enrolled')
df['avg_rating_180d'] = df['avg_rating_180d'].fillna(df['avg_rating_180d'].median())

cat_cols = ['city_tier','age_group','acquisition_channel','loyalty_tier','preferred_category','marketing_consent']
for c in cat_cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))

X = df[FEATURE_COLS]; y = df[TARGET]; splits = df['split']
X_train = X[splits=='train']; y_train = y[splits=='train']
X_val   = X[splits=='validation']; y_val = y[splits=='validation']
X_test  = X[splits=='test']; y_test = y[splits=='test']

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Overall churn rate: {y.mean():.3f}")

# ── Baseline: Logistic Regression ────────────────────────────────────────────
pipe_lr = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
pipe_lr.fit(X_train, y_train)

# ── Stronger: Random Forest ───────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                             class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# ── Threshold Selection ───────────────────────────────────────────────────────
# Business logic: missing a churner costs ~₹1,500 avg LTV; sending unnecessary offer costs ~₹200
# Therefore optimize for recall, set threshold to 0.40
THRESHOLD = 0.40

y_prob_val = rf.predict_proba(X_val)[:,1]
y_prob_test = rf.predict_proba(X_test)[:,1]
y_pred_test = (y_prob_test >= THRESHOLD).astype(int)
cm = confusion_matrix(y_test, y_pred_test, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

# ── Charts ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ROC curves
RocCurveDisplay.from_estimator(pipe_lr, X_val, y_val, ax=axes[0], name='Logistic Regression')
RocCurveDisplay.from_estimator(rf, X_val, y_val, ax=axes[0], name='Random Forest')
axes[0].set_title('ROC Curve (Validation)', fontsize=12)

# Feature importance
fi = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True).tail(15)
fi.plot(kind='barh', ax=axes[1], color='#3F51B5')
axes[1].set_title('Top 15 Feature Importances', fontsize=12)
axes[1].set_xlabel('Importance')

# Churn probability distribution
axes[2].hist(y_prob_test[y_test==0], bins=30, alpha=0.6, label='Retained', color='green')
axes[2].hist(y_prob_test[y_test==1], bins=30, alpha=0.6, label='Churned', color='red')
axes[2].axvline(THRESHOLD, color='black', linestyle='--', label=f'Threshold={THRESHOLD}')
axes[2].set_title('Churn Probability Distribution (Test)', fontsize=12)
axes[2].set_xlabel('Predicted Churn Probability')
axes[2].legend()

plt.tight_layout()
plt.savefig('charts/model_evaluation.png', dpi=120)
plt.close()

# ── Save outputs ──────────────────────────────────────────────────────────────
joblib.dump(rf, 'model.pkl')
print("model.pkl saved")

metrics = {
    "model": "RandomForestClassifier",
    "threshold": THRESHOLD,
    "validation": {
        "logistic_regression": {"roc_auc": round(roc_auc_score(y_val, pipe_lr.predict_proba(X_val)[:,1]),4)},
        "random_forest":       {"roc_auc": round(roc_auc_score(y_val, y_prob_val),4),
                                "pr_auc":  round(average_precision_score(y_val, y_prob_val),4),
                                "f1":      round(f1_score(y_val,(y_prob_val>=THRESHOLD).astype(int)),4)}
    },
    "test": {
        "roc_auc":   round(roc_auc_score(y_test, y_prob_test),4) if y_test.nunique() == 2 else None,
        "pr_auc":    round(average_precision_score(y_test, y_prob_test),4) if y_test.nunique() == 2 else None,
        "f1":        round(f1_score(y_test, y_pred_test),4),
        "precision": round(precision_score(y_test, y_pred_test),4),
        "recall":    round(recall_score(y_test, y_pred_test),4),
        "accuracy":  round(accuracy_score(y_test, y_pred_test),4),
        "confusion_matrix": {"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
    },
    "top_10_features": dict(sorted(zip(FEATURE_COLS, rf.feature_importances_), key=lambda x:-x[1])[:10])
}
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("metrics.json saved")
print("\nTest ROC-AUC:", metrics['test']['roc_auc'])
print("Test Recall:", metrics['test']['recall'])
print("Test Precision:", metrics['test']['precision'])
