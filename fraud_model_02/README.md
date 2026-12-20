# fraud_model_02 — three-submodel fraud system (weekly retrain, iteration 2)

Retrained on the **combined** transaction logs of the two simulation runs:

- `../cc_fraud_sim/output/transactions.csv` (2026-01-01 → 2026-03-01)
- `../cc_fraud_sim_02/output/transactions.csv` (2026-03-02 → 2026-04-30, produced
  with iteration-1's model in the loop)

→ **115,397 transactions over 120 days.** Per the brief, **only these two
`transactions.csv` files are used** — no `merchants.csv`, `account_changes.csv`,
or any other side table. (The two features iteration 1 drew from those tables —
merchant risk and the ATO account-change flag — are therefore dropped; all
signals here come from the transaction rows themselves.)

**Objective:** maximise TPR (fraud caught) at **FPR = 2%**, evaluated against the
true `is_fraud` label on a held-out, latest-in-time test period.

| Held-out test (FPR = 2%) | TPR |
|---|---|
| Submodel 1 only (chargeback scorer) | 0.947 |
| Submodel 2 only (augmented scorer) | 0.935 |
| **Submodels 1+2 combined + rules** | **0.947** |

(Iteration 1, on 60 days only, reached 0.898. More data + self-training lifts it
to 0.947, with `card_testing`, `account_takeover`, `card_testing_cashout` and
`cnp_high_value` all at 100% recall on the test period.)

---

## The three submodels

### Submodel 1 — chargeback scorer (`artifacts/scoring_model_1.joblib`)
A `HistGradientBoostingClassifier` trained where **only chargebacks are labelled
fraud** (`is_chargeback`). This is the sole trustworthy after-the-fact signal a
real issuer sees. It is a *noisy, partial* proxy — and in the combined data it is
now **even sparser**: deploying iteration 1 in `cc_fraud_sim_02` declined 455
frauds that then never settled, so chargebacks fell from 332 (period 1) to 142
(period 2). A model that catches fraud starves its own future chargeback signal.

### Submodel 2 — augmented (self-training) scorer (`artifacts/scoring_model_2.joblib`)
Trained where a transaction is positive if it **charged back OR** submodel 1
gives it a **high fraud probability**. This directly counteracts the chargeback
depletion above: the fraud modes M1 catches best (e.g. card-testing) but that
rarely charge back are re-introduced as positives, so M2 sees a fuller picture of
fraud.

To avoid a model trusting its own memorised training scores, the M1 scores that
define the pseudo-labels are **cross-fitted** (5-fold out-of-fold): each training
row is scored by an M1 that never saw it. The top **1%** of non-chargeback rows
by cross-fitted score become pseudo-positives (689 added on top of 360
chargebacks → 1,049 M2 positives). This submodel exists **only from iteration 2
onward**, because it needs iteration-1 model scores to be available — exactly the
condition the brief specifies.

### Submodel 3 — rules system (`artifacts/rules.json`)
Makes the final **approve / decline** decision from the **combined score** *and*
raw attributes:

> **reject** if *(any active rule fires)* **OR** *(combined_score ≥ threshold)*

Rules and the score threshold **share one 2% FPR budget** (rules consume part, the
threshold spends the rest). Rule selection is two-part:

- **Always-on, ultra-high-precision rules** (validation legit-firing ≤ 0.05%) are
  kept as a stable safety floor — they cost ~no budget and protect against the ML
  scorer drifting in a later weekly retrain. Here `card_testing`
  (`small_amount AND n_txn_1h ≥ 2`) qualifies at **0.009%** legit-firing.
- **Costlier rules** are added greedily only if they raise validation TPR within
  budget. On this data none do — the two scorers already absorb what
  `far_from_home` / `cnp_high_value` would catch, and forcing `cnp_high_value`
  in actually *drops* TPR to 0.71 by pushing the score threshold up. So the tuner
  correctly leaves them out. (`geo_impossible` is rejected outright: legit
  cross-city trips make it fire on ~9% of legitimate transactions.)

## Optimal score combination (`artifacts/combiner.json`)

The two scores are merged and the method is **chosen on validation**:

- a **convex weight** `combined = α·s1 + (1−α)·s2` (line-searched α), vs.
- a **logistic stacker** on `[s1, s2]`.

Validation picks the convex combiner with **α = 0.30** (i.e. 0.3·M1 + 0.7·M2),
tying the stacker at 0.951 validation TPR but with one parameter instead of
three. On test the combination matches the best single scorer (0.947) and never
underperforms it — the intended safety property.

Diagnostic: against the *true* fraud label on test, M1 ranks at ROC-AUC 0.981 /
AP 0.947 and M2 at 0.985 / 0.935 — the self-training scorer ranks slightly
better overall, which is why it carries most of the combined weight.

---

## Process

1. **Combine & de-scope.** Concatenate the two logs; read only the shared
   transaction columns (the `model_score` / `rule_fired` / `model_decision`
   columns that exist in dataset 2 are **not** used as features — dataset 1 lacks
   them, which would create train/serve skew).
2. **Causal features** (`features.py`) — per-account rolling amount / velocity /
   geo / recency features, each using only a transaction's own past.
3. **Temporal 60/20/20 split** (train ≤ 2026-03-14, valid ≤ 2026-04-07, test
   after) — no shuffling, so no look-ahead. Train the scorers; calibrate the
   combiner, rules and threshold on validation against true fraud; report on the
   untouched test period.
4. **Fit** submodel 1, cross-fit it for pseudo-labels, fit submodel 2, choose the
   combiner, design the rules system, set the FPR = 2% operating point.
5. **Evaluate** the ladder (M1 → M2 → combined → combined+rules) on test.

## Files

```
fraud_model_02/
├── features.py      # causal features (transactions-only)
├── train.py         # fits all submodels, combiner, rules; writes metrics
├── predict.py       # FraudModel.load().predict(txns) -> scores + reject
├── requirements.txt
└── artifacts/
    ├── scoring_model_1.joblib   # submodel 1
    ├── scoring_model_2.joblib   # submodel 2
    ├── combiner.json            # optimal score combination
    ├── rules.json               # submodel 3 (active rules + threshold + defs)
    ├── feature_meta.json
    └── metrics.json             # full evaluation report
```

## Reproduce

```bash
cd fraud_model_02
../.venv_model/bin/python train.py      # rewrites artifacts/ + metrics.json
../.venv_model/bin/python predict.py <transactions.csv>
```

## Evaluation caveat (feature history)

The authoritative metrics come from `train.py`, which builds features over the
**full 120-day timeline and then splits** — so every test transaction carries its
account's true prior history. If you instead call `predict.py` on a *slice* of
transactions in isolation, the rolling/velocity features cold-start at the slice
boundary and scores shift (e.g. a lower apparent FPR). In production the model
must be fed each transaction with the account's running history (streaming
state), which is what the full-timeline evaluation emulates.

## Where this sits in the weekly loop

This is iteration 2 of *train → deploy → collect → retrain*. The chargeback
depletion visible in the combined data is the core reason submodel 2 exists: once
a model is live, its own high-confidence scores must supplement the shrinking
chargeback signal as training labels. The next iteration would deploy this model
(as `cc_fraud_sim_02` deployed iteration 1) and retrain on the enlarged log.
