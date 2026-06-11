# Model Card — D2C Customer Churn Prediction Model

**Model version:** 1.0  
**Last updated:** 2025-09-30  
**Intended audience:** Product, Marketing, Customer Success teams  

---

## 1. Model Overview

| Field | Detail |
|---|---|
| **Model type** | Random Forest Classifier (300 trees, max depth 8) |
| **Task** | Binary classification — will a customer churn in the next 60 days? |
| **Output** | Probability of churn (0.0–1.0) + binary prediction at threshold 0.40 |
| **Training data** | 1,728 customers, snapshot 2025-09-30 |
| **Intended deployment** | Internal CRM API for retention campaign targeting |

---

## 2. Data Used

All features are derived from data available **on or before 2025-09-30**. No post-snapshot information is used.

| Feature Group | Features | Source |
|---|---|---|
| Recency/Engagement | recency_days, last_visit_days_ago | orders.csv, web_events |
| Transaction | frequency_180d, monetary_180d, return_rate_180d, avg_discount_pct | orders.csv |
| Support | ticket_count_90d, negative_ticket_rate_90d, avg_resolution_hours | support_tickets.csv |
| Web activity | sessions_30d, product_views_30d, cart_adds_30d, email_opens | web_events_snapshot.csv |
| Customer profile | city_tier, age_group, acquisition_channel, loyalty_tier | customers.csv |

**Excluded:** `churn_next_60d`, `split`, any order after 2025-09-30.

---

## 3. Performance

| Metric | Validation | Test |
|---|---|---|
| ROC-AUC | 0.881 | 0.885 |
| PR-AUC | 0.856 | 0.873 |
| F1 Score | 0.769 | 0.827 |
| Precision | — | 0.779 |
| Recall | — | 0.881 |
| Accuracy | — | 0.816 |

**Threshold:** 0.40 (business-tuned for high recall — catching churners is more valuable than avoiding false alarms)

**Confusion Matrix (test):** TN=126 | FP=42 | FN=20 | TP=148

---

## 4. Top Predictive Features

1. `recency_days` (34.0%) — Days since last order. Most powerful single predictor.
2. `last_visit_days_ago` (20.9%) — Days since last web/app visit.
3. `monetary_180d` (9.9%) — Total spend in last 180 days.
4. `frequency_180d` (5.2%) — Order count in last 180 days.
5. `product_views_30d` (3.9%) — Recent product browsing activity.

Recency + last visit together account for 55% of model importance — the model is fundamentally a behavioural disengagement detector.

---

## 5. Limitations

- **No causal claims:** A high churn probability does not mean we know *why* the customer is at risk. Do not use the score alone to decide intervention type — combine with segment profile and support ticket history.
- **New customers (< 90 days tenure):** Recency-based features are misleading for new customers who haven't had time to build a purchase history. Model reliability is lower for this group.
- **Offline purchases:** The model only sees online/app orders. Customers who buy at physical retail or via partners will appear churned when they have not.
- **Score drift:** Churn patterns may shift seasonally (festival seasons, summer). The model should be retrained quarterly or whenever the churn rate deviates more than ±5 percentage points from training baseline.
- **Class balance:** Training data has ~47% churn rate. If the true rate changes significantly, recalibrate the threshold.

---

## 6. Ethical Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Demographic bias: age group or city tier as proxy for income | Medium | Monitor churn prediction rates across demographic groups quarterly |
| Discount dependency amplification | Medium | Do not offer discounts to "Discount-Sensitive" segment — use the segment model, not just churn score |
| Privacy: customer behavioural data in API requests | Medium | Ensure API requests are logged only for model monitoring, not for ad targeting beyond CRM use |
| Over-automation: removing human judgment | Low | High-value customers (monetary > ₹2,000) should have their prediction reviewed by a customer success team member before automatic intervention |

---

## 7. Monitoring Needs

| What to Monitor | Frequency | Alert Threshold |
|---|---|---|
| Overall churn rate drift | Weekly | ±5% from training baseline (47%) |
| Feature distribution shift (recency, sessions) | Monthly | KS-statistic > 0.2 vs training distribution |
| Model accuracy on resolved cases | Monthly | ROC-AUC drop below 0.82 |
| False negative rate (high-value customers) | Weekly | FN rate > 20% for monetary_180d > ₹1,500 |

---

## 8. When NOT to Use This Model

- **Do not use as the sole basis for customer account decisions** (e.g., restricting access, automatic offers above ₹500)
- **Do not use for customers who have explicitly opted out of marketing** — check `marketing_consent = No` before any outreach
- **Do not use for B2B or bulk-purchase accounts** — this model is trained on individual D2C consumers
- **Do not use after 2026-03-31 without retraining** — the model is expected to degrade as customer behaviour evolves
