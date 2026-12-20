# cc_fraud_sim_02 — simulation with the fraud model in the loop

This is a continuation of [`../cc_fraud_sim`](../cc_fraud_sim) that puts the
model trained in [`../fraud_model`](../fraud_model) **into production inside the
simulation**: every transaction is scored, and the ones the model flags as fraud
are **declined** before they can settle.

It generates **60 additional days** of activity (2026-03-02 → 2026-04-30),
picking up exactly where the original 60-day run (2026-01-01 → 2026-03-01) left
off, and writes the labelled log — now with model-decision columns — to
[`output/`](output). (The base simulator's own README is kept as
`README_base_simulator.md`.)

## What changed vs. the base simulator

The entity/behaviour engine (`ccsim/`) is unchanged. Two files are added and one
new entry point drives them:

| File | Role |
|------|------|
| `ccsim/model_gate.py` | Thin adapter that loads `../fraud_model` and scores `Transaction`s with the exact same features / scorer / rules used offline. |
| `ccsim/simulation_gated.py` | Orchestrator that runs the model in the loop, declines flagged transactions, and suppresses their chargebacks. |
| `simulate_with_model.py` | CLI entry point (continuation dates + seeds). |

### How the model is used in the loop

1. **Same world, new period.** The population (banks, accounts, merchants,
   products, fraudsters) is rebuilt with the *original* seed so this is the same
   economy the model was trained on; transactions are generated for a new 60-day
   window with a *fresh* activity seed so the period is genuinely new (not a
   replay).
2. **Score.** Each transaction is scored with the trained model. Features are
   **causal** (each txn uses only prior activity for its account), so scoring in
   the loop matches offline scoring. Declined *attempts* still count toward
   later velocity features — exactly as an issuer would observe them.
3. **Decide.** `model_decision = "rejected"` iff *(any active rule fires)* **OR**
   *(model_score ≥ threshold)* — the FPR = 2% operating point from
   `../fraud_model/artifacts/rules.json`.
4. **Settle.** A **declined charge never settles, so it can never become a
   chargeback.** Chargebacks are therefore assigned only to *approved*
   transactions. This is the mechanism by which a production model reduces fraud
   losses.

## Output

`output/transactions.csv` has the base schema plus three columns:

| column | meaning |
|--------|---------|
| `model_score` | model's fraud probability (chargeback-trained scorer) |
| `rule_fired` | 1 if a rejection rule fired (e.g. card-testing burst) |
| `model_decision` | `approved` or `rejected` (rejected = declined) |

`is_fraud` / `fraud_type` (ground truth) and `is_chargeback` are retained so the
dataset can be used to train the *next* weekly model. Reference CSVs
(`accounts`, `merchants`, …) and `simulation_summary.json` are written alongside.
Transaction IDs continue from the previous dataset (`TXN00057500`+).

## Measured impact of the model (this run)

From `output/simulation_summary.json`:

| metric | value |
|--------|-------|
| Transactions | 57,898 (fraud 0.87%) |
| Rejected by model | 1,663 (2.87%) |
| **Fraud caught (recall)** | **455 / 505 = 90.1%** |
| Legit declined (FPR) | 1,208 / 57,393 = **2.10%** |
| Chargebacks *with* model | 142 |
| Chargebacks *without* model (counterfactual) | 314 |
| **Chargebacks prevented** | **172 (54.8% reduction)** |

The operating point reproduces the offline held-out estimate (≈0.90 TPR at ≈2%
FPR), confirming the model behaves in the simulated production loop as it did in
evaluation. The counterfactual chargeback figure is computed by re-running the
chargeback assignment on the full (un-gated) transaction set.

Recall by fraud mode: `account_takeover` 1.00, `card_testing_cashout` 1.00,
`card_testing` 0.97, `stolen_card_spree` 0.82, `cnp_high_value` 0.71,
`geo_anomaly` 0.50 (the last has very few cases).

## Run

```bash
cd cc_fraud_sim_02
# needs the modelling env (pandas/scikit-learn/joblib) + Faker:
../.venv_model/bin/python simulate_with_model.py
```

Options: `--start-date`, `--days`, `--activity-seed` (new period),
`--population-seed` (keep = original world), `--output-dir`.

## Why this matters for the weekly-retraining loop

This closes one cycle of the intended process: *train a model → deploy it in
(simulated) production → collect the new, model-influenced data*. Note the
feedback the data now exhibits — blocked fraud no longer produces chargebacks, so
the chargeback signal for the modes the model catches best (e.g. card-testing)
shrinks in the next window. That is precisely the dynamic that motivates the
low-score self-labelling submodel described in `../fraud_model/README.md`: once a
model is live, its own scores must supplement chargebacks as training labels.
