# Credit-card fraud: synthetic simulator + iterative fraud models

An end-to-end, fully **synthetic** project that (1) simulates a credit-card
economy with realistic fraud and chargebacks, (2) trains a fraud-detection model
optimised for **high TPR at a fixed 2% false-positive rate**, (3) puts that model
back into the simulation to generate the next period's data, and (4) retrains an
improved model on the combined logs. It demonstrates one full turn of a
**weekly train → deploy → collect → retrain** loop.

All people, cards, banks, merchants and products are fabricated — no real PII and
no real card numbers (card numbers are Luhn-valid but randomly generated).

## Pipeline

| Stage | Folder | What it does |
|-------|--------|--------------|
| 1. Simulate | [`cc_fraud_sim/`](cc_fraud_sim) | Generates a labelled transaction log (6 fraud modes + chargebacks only loosely coupled to fraud). |
| 2. Model v1 | [`fraud_model/`](fraud_model) | **Scoring model** trained on *chargebacks only* + a **rules system**; reject = rule OR score ≥ threshold. |
| 3. Deploy | [`cc_fraud_sim_02/`](cc_fraud_sim_02) | Re-runs the simulation 60 more days with model v1 **in the loop**, declining flagged transactions (declines never charge back). |
| 4. Model v2 | [`fraud_model_02/`](fraud_model_02) | Retrains on the **combined** logs: two scorers (chargeback + self-training) optimally combined, plus the rules system. |

Each folder has its own README with the full method and metrics.

## Headline results (held-out, latest-in-time test, FPR = 2%)

| Model | TPR (fraud caught) |
|-------|--------------------|
| `fraud_model` (v1, 60 days) | **0.898** |
| `fraud_model_02` (v2, combined 120 days) | **0.947** |

Deploying v1 in the simulation (stage 3) caught **90.1%** of fraud at **2.1%** FPR
and **prevented ~55% of chargebacks**. A key dynamic this exposes: a model that
blocks fraud starves its own future chargeback signal — which is exactly why v2
adds a **self-training scorer** that also treats high-confidence model scores as
fraud labels.

## Why the design is shaped this way

- **Train on chargebacks, evaluate on truth.** Chargebacks are the only
  fraud signal a real issuer observes after the fact, but they are noisy and
  partial (here ~44% of fraud charges back; ~34% of chargebacks aren't fraud).
  The scoring models learn from this weak label; evaluation uses the simulator's
  ground-truth `is_fraud` at the 2% FPR operating point.
- **Rules catch what chargebacks miss.** Card-testing (tiny, high-velocity
  probes) rarely charges back, so a high-precision rule layer backstops the
  scorer.
- **Causal features, temporal splits.** Every feature uses only a transaction's
  own past, and train/validation/test are split by time — so the offline
  numbers reflect production behaviour.

## Quickstart

```bash
# one environment works for every stage
python3 -m venv .venv && source .venv/bin/activate
pip install -r cc_fraud_sim/requirements.txt         # simulator (Faker)
pip install -r fraud_model/requirements.txt          # modelling stack

# 1) generate the first dataset
cd cc_fraud_sim && python simulate.py && cd ..
# 2) train model v1
cd fraud_model && python train.py && cd ..
# 3) generate 60 more days with v1 in the loop
cd cc_fraud_sim_02 && python simulate_with_model.py && cd ..
# 4) retrain model v2 on the combined logs
cd fraud_model_02 && python train.py && cd ..
```

> The generated CSVs are not committed (they are large and reproducible). Running
> the steps above recreates them under each `*/output/` directory.

## Notes

- Everything here is synthetic data generated for fraud-model development.
- Gradient boosting uses scikit-learn's `HistGradientBoostingClassifier` (no
  native/OpenMP dependency), so the stack installs cleanly across platforms.
