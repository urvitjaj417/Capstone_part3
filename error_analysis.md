# Error Analysis — Churn Prediction Model

**Model:** RandomForestClassifier  
**Threshold:** 0.40  
**Test Set:** 336 customers  
**Confusion Matrix:** TN=126, FP=42, FN=20, TP=148  

---

## Business Risk by Error Type

| Error Type | Definition | Business Risk | Impact |
|---|---|---|---|
| **False Positive** | Predicted churn, actually retained | Low-medium — unnecessary retention spend | ₹150–500 wasted per FP customer |
| **False Negative** | Predicted retained, actually churned | HIGH — missed intervention opportunity | Lost customer LTV (₹1,000–5,000+) |

**Decision:** A threshold of 0.40 (vs default 0.50) was chosen because missing a churner (FN) is more costly than sending an unnecessary retention offer (FP). At 0.40, recall = 88.1% meaning we catch 88 of every 100 churners. The cost of the 20 missed churners at average LTV far exceeds the cost of the 42 unnecessary retention offers.

---

## False Positive Cases (Model Predicted Churn; Customer Was Retained)

### FP1 — CUST00044
**Profile:** Recency=72d, Frequency=1, Monetary=₹900, Sessions=6, Tickets=0, Returns=0%  
**Churn Prob:** 0.498 (borderline)  
**Why the model erred:** Moderate recency (72d) and low frequency look like a disengaging pattern, but 6 sessions in the last month signals the customer was still actively browsing. The model underweights session activity relative to recency.  
**Business risk:** Low. Sending a retention offer to an already-retained customer wastes ~₹150 in campaign cost but causes no harm.

### FP2 — CUST00109
**Profile:** Recency=92d, Frequency=2, Monetary=₹1,622, Sessions=1, Tickets=0, Returns=0%  
**Churn Prob:** 0.637  
**Why the model erred:** 92-day recency and only 1 session is a strong churn signal pattern. This customer was retained but genuinely was at risk — they may have purchased just before the 60-day window closed. The model was arguably correct to flag them.  
**Business risk:** Very low. Correctly targeted for retention; they stayed.

### FP3 — CUST00335
**Profile:** Recency=148d, Frequency=2, Monetary=₹1,328, Sessions=7, Tickets=0  
**Churn Prob:** 0.686  
**Why the model erred:** High recency despite 7 sessions in 30 days. This is an unusual combination — the customer may be a seasonal shopper who browsed but bought outside the feature window.  
**Business risk:** Low. Retention offer sent unnecessarily.

### FP4 — CUST00437
**Profile:** Recency=151d, Frequency=1, Monetary=₹729, Sessions=0, Tickets=0  
**Churn Prob:** 0.906 (very confident wrong prediction)  
**Why the model erred:** Zero sessions and 151-day recency is a near-perfect churn profile. Yet this customer retained. Possible explanation: offline purchase, word-of-mouth reorder, or purchased via a different channel not captured in web events.  
**Business risk:** Medium. Sent a high-confidence "retention offer" to a customer who didn't need it.

### FP5 — CUST00491
**Profile:** Recency=97d, Frequency=1, Monetary=₹541, Sessions=10, Return Rate=100%, Tickets=1  
**Churn Prob:** 0.638  
**Why the model erred:** 100% return rate and a ticket are strong churn signals, but 10 sessions suggest genuine interest. Customer may have returned an item due to sizing/fit issue rather than dissatisfaction, and planned to repurchase.  
**Business risk:** Low. This customer might actually benefit from a product-match recommendation.

---

## False Negative Cases (Model Predicted Retained; Customer Churned)

### FN1 — CUST00184
**Profile:** Recency=14d, Frequency=3, Monetary=₹2,457, Sessions=6, Tickets=0, Returns=0%  
**Churn Prob:** 0.056 (very confident wrong)  
**Why the model erred:** Very recent purchase (14 days ago) and high frequency/spend — this looks like a Champion customer. Yet they churned within 60 days. Possible explanation: the recent purchase was final/impulse buy before leaving, or a subscription cancellation post-purchase.  
**Business risk:** HIGH. This is a high-value customer (₹2,457 spend) who churned without warning. The model completely failed to identify them. This type of FN is the most damaging.

### FN2 — CUST00247
**Profile:** Recency=57d, Frequency=2, Monetary=₹937, Sessions=5, Tickets=0  
**Churn Prob:** 0.372 (just below threshold)  
**Why the model erred:** Borderline case — 0.372 probability just missed the 0.40 threshold. Medium recency and frequency give mixed signals. Lowering the threshold to 0.35 would have caught this customer.  
**Business risk:** Medium. ₹937 LTV lost; marginal retention cost would have been justified.

### FN3 — CUST00414
**Profile:** Recency=3d, Frequency=1, Monetary=₹311, Sessions=5, Tickets=1, Return Rate=100%  
**Churn Prob:** 0.345  
**Why the model erred:** 3-day recency is extremely recent — the model sees this as retained. But the 100% return rate and 1 ticket suggest the customer just returned their only order and is effectively churning. The model doesn't capture "churned after returning everything."  
**Business risk:** Medium-low. Low monetary value, but a returned-everything customer should trigger a service recovery workflow.

### FN4 — CUST00438
**Profile:** Recency=64d, Frequency=3, Monetary=₹2,466, Sessions=6, Tickets=2, Return Rate=100%  
**Churn Prob:** 0.321  
**Why the model erred:** High frequency and spend make this look like a retained customer. But 2 tickets and 100% return rate strongly suggest ongoing product/service issues. The model underweights the combination of high value + high return + multiple tickets.  
**Business risk:** VERY HIGH. ₹2,466 LTV lost. This customer had clear distress signals (2 tickets, 100% returns). A rule-based alert — "high value + 100% return + multiple tickets = escalate to customer success" — would have caught this without relying on the model.

### FN5 — CUST00592
**Profile:** Recency=20d, Frequency=1, Monetary=₹627, Sessions=3, Tickets=0  
**Churn Prob:** 0.187  
**Why the model erred:** Very recent (20 days) single purchase with no complaints. Classic new customer who doesn't repeat. The model's recency feature dominates and masks the low frequency signal.  
**Business risk:** Low. New customer churn is hard to predict; the correct intervention was a second-purchase nurture sequence after the first order.

---

## Key Patterns in Errors

**False Positives share:**
- High recency but compensating web activity (sessions)
- Borderline recency (72–150 days) near the model's decision boundary

**False Negatives share:**
- Deceptively recent recency masking longer-term disengagement
- High return rate + multiple tickets (pattern FN4) — model underweights combined distress signals
- New single-purchase customers — low model confidence by design

**Recommended Model Improvements:**
1. Add a `high_risk_flag = (return_rate > 0.8) AND (ticket_count > 1)` interaction feature
2. Consider a separate lightweight model for new customers (tenure < 90 days) where recency is a misleading signal
3. Explore threshold 0.35 to reduce high-value FNs at acceptable FP cost
