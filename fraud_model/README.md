# Fraud model

A two-submodel fraud-detection system for the credit-card transaction log in
`../cc_fraud_sim/output/transactions.csv`.

**Objective:** maximise the true-positive rate (fraud caught) at a fixed
false-positive rate of **FPR = 2%** (legit transactions wrongly rejected).

| Operating point (held-out test, FPR = 2%) | TPR (fraud caught) | FPR |
|---|---|---|
| Submodel 1 only (scoring model) | **0.874** | 1.96% |
| Submodel 1 + Submodel 2 (rules) | **0.898** | 1.98% |

---

## The two submodels

The task asks for a system built from:

1. **A scoring model** trained on data where **only chargebacks are labelled as
   fraud** (`fraud_model/artifacts/scoring_model.joblib`).
2. **A rules system** that decides which transactions are **rejected**, using the
   model score together with other transaction attributes
   (`fraud_model/artifacts/rules.json`).

### Why this shape is the right one

The training label is deliberately *not* the ground-truth fraud flag — it is the
**chargeback**, because that is the only fraud signal a real issuer observes after
the fact. In this data the chargeback label is a **noisy, partial proxy**:

- `P(chargeback | fraud) = 43.6%` — over half of true fraud never charges back,
- `P(fraud | chargeback) = 66.3%` — a third of chargebacks are *not* fraud
  (friendly fraud, "product not received", duplicate charges, …).

So the scoring model must learn fraud behaviour from a label that is both
incomplete and contaminated. The rules layer then repairs the one systematic gap
that a chargeback-trained model cannot close on its own (see below).

---

## Process

### 1. Data understanding
57,499 transactions over Jan–Mar 2026; true fraud rate 0.88%, chargeback rate
0.58%. Six fraud modes are present (`card_testing`, `stolen_card_spree`,
`account_takeover`, `cnp_high_value`, `geo_anomaly`, `card_testing_cashout`).
Crucially, chargeback coverage varies wildly by mode — `card_testing` (the single
largest mode) charges back only **~15%** of the time, because the probing amounts
are tiny and rarely disputed. That is the gap the rules layer targets.

### 2. Causal feature engineering (`features.py`)
Every feature is computed from **only the information available at or before each
transaction's timestamp** for that account (sorted by time, per-account rolling /
expanding windows). This prevents temporal leakage so the offline numbers reflect
production behaviour. Features:

- **Amount**: `log_amount`, `amount`, `amount_z` (vs the account's own prior
  spend), `small_amount` (< $5 probing flag).
- **Velocity**: `gap_sec_log` (time since the account's previous txn),
  `n_txn_1h`, `n_txn_24h`, `amt_sum_1h`, `amt_sum_24h`.
- **Geo**: `distance_from_home_km`, `implied_speed_kmh` (haversine between
  consecutive txns ÷ elapsed time — impossible-travel signal), `is_international`.
- **Merchant / context**: `merchant_risk` (from `merchants.csv`),
  `merchant_category`, `channel`, `entry_mode`, `new_merchant`.
- **Time**: `hour`, `dow`, `is_night`.
- **Account**: `account_txn_index` (tenure), `susp_change_recent`
  (suspicious contact-info change in the prior 7 days — the account-takeover
  signal from `account_changes.csv`).

### 3. Honest evaluation protocol
A **temporal 60 / 20 / 20 split** (no shuffling):

- **Train (60%)** — fit the scoring model on `is_chargeback`.
- **Valid (20%)** — calibrate the rules system and the FPR = 2% operating point
  against the *true* fraud label (the labelling/threshold-review step an analyst
  would perform on reviewed data).
- **Test (20%, latest in time)** — the reported numbers. Never touched during
  fitting or tuning.

### 4. Submodel 1 — scoring model
`HistGradientBoostingClassifier` (gradient-boosted trees; handles categoricals
natively, no scaling needed, robust to the class imbalance via
`class_weight="balanced"`). Trained purely on the chargeback label.

A telling diagnostic: on the test period the scorer ranks **true fraud**
(ROC-AUC 0.948, AP 0.873) far better than it ranks the **chargeback label it was
trained on** (ROC-AUC 0.754, AP 0.221). The behavioural patterns it learns
generalise past the noisy proxy — exactly what we want.

### 5. Submodel 2 — rules system
The rules system makes the final **reject** decision from the model score *and*
raw attributes:

> **reject** if *(any active rule fires)* **OR** *(model_score ≥ threshold)*

Five candidate high-precision rules encode fraud modes that charge back rarely:

| rule | condition | targets |
|---|---|---|
| `card_testing` | `small_amount AND n_txn_1h ≥ 2` | rapid tiny probes |
| `geo_impossible` | `implied_speed_kmh > 900` | impossible travel |
| `ato_recent_change` | `susp_change_recent AND amount > 100` | account takeover |
| `cnp_high_value` | `ecommerce AND amount > 1500 AND merchant_risk > 0.45` | high-value CNP |
| `far_from_home` | `distance_from_home_km > 4000 AND amount > 150` | spending spree |

Rules and the score threshold **share one FPR budget**: rules consume part of the
2%, and the score threshold is set to spend exactly the remainder, so the combined
FPR still lands on 2%. A greedy selector keeps a rule only if it *raises* validation
TPR within budget. On this data it selects **`card_testing`** — the one mode the
chargeback-trained scorer genuinely under-catches — lifting card-testing recall
from 0.92 → 0.97 and overall TPR from 0.874 → 0.898. The other modes are already
caught by the scorer, so forcing their rules would only waste budget; the selector
correctly leaves them out.

### 6. Result
At the held-out 2% FPR operating point the system catches **89.8% of true fraud**.
Per-mode recall on the test period:

| fraud mode | recall (score → score+rules) |
|---|---|
| account_takeover | 1.00 → 1.00 |
| card_testing | 0.92 → **0.97** |
| stolen_card_spree | 0.84 → 0.84 |
| card_testing_cashout | 0.83 → 0.83 |
| cnp_high_value | 0.60 → 0.60 |
| geo_anomaly | 0.50 → 0.50 |

(The last two have very few test cases — 5 and 4 — so their estimates are noisy.)

---

## Files

```
fraud_model/
├── features.py      # causal feature engineering (shared by train & predict)
├── train.py         # fits both submodels, tunes the FPR=2% point, writes metrics
├── predict.py       # FraudModel.load().predict(...) -> model_score, rule_fired, reject
├── requirements.txt
└── artifacts/
    ├── scoring_model.joblib   # submodel 1
    ├── rules.json             # submodel 2 (active rules + threshold + defs)
    ├── feature_meta.json      # feature contract
    └── metrics.json           # full evaluation report
```

## Reproduce

```bash
cd fraud_model
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                       # retrains, rewrites artifacts/ + metrics.json
python predict.py ../cc_fraud_sim/output/transactions.csv \
                  ../cc_fraud_sim/output/merchants.csv \
                  ../cc_fraud_sim/output/account_changes.csv
```

## Notes on the weekly-retraining goal

The broader aim is a *sequence* of weekly models. This design supports it: the
scorer trains on chargebacks (available in production), the rules layer plugs the
chargeback-blind spot, and the whole thing is re-fit by re-running `train.py` on an
expanded window. The one extension the full spec mentions — a second scoring model
that also treats *low-scoring transactions flagged by the previous model* as fraud
(self-training / label propagation) — is intentionally **not** included here,
because the current task specifies a two-submodel system; it would slot in as a
submodel between the scorer and the rules once a first model is in production and
its scores are available as labels.
```
