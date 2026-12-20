# Credit-Card Commerce & Fraud Simulator

A synthetic-data generator that simulates a small credit-card economy and emits
a **labelled transaction log** for developing and benchmarking fraud-detection
models. All people, cards, banks, merchants and products are fabricated — no
real PII or real card numbers are involved (card numbers are Luhn-valid but
random).

## What it simulates

| Actor / object | Default count | Notes |
|----------------|---------------|-------|
| Banks          | 5    | Each has a 6-digit BIN used to issue cards |
| Accounts / owners | 1000 | Name, address, phone, email, geolocated home, one card each |
| Merchants      | 60   | 16 categories with MCCs, locations, channel, risk score |
| Products       | 300  | Priced within each category's band, tied to a merchant |
| Fraudsters     | 20   | Each with a base location (often foreign) and a strategy |

Legitimate spending is driven by a per-cardholder behavioural profile: a home
location, preferred merchant categories, a log-normal spend distribution, a low
daily transaction rate, recurring subscriptions, and occasional legitimate
travel (so geographic outliers are *not* automatically fraud).

## Fraud modes (the `fraud_type` label)

| `fraud_type`            | Signal it exposes |
|-------------------------|-------------------|
| `card_testing`          | Many **tiny** authorisations at **high velocity** (probing) |
| `card_testing_cashout`  | A large purchase right after a successful probe |
| `stolen_card_spree`     | Rapid burst of mid/large buys far from home |
| `account_takeover`      | Contact info changed, then high-value CNP orders (see `account_changes.csv`) |
| `geo_anomaly`           | Two card-present buys implying **impossible travel** |
| `cnp_high_value`        | Large card-not-present buys at high-risk merchants |

Legitimate transactions have `is_fraud = 0` and an empty `fraud_type`.

## Chargebacks

Each transaction also carries an `is_chargeback` (0/1) flag and a
`chargeback_reason`. Chargebacks are **only loosely coupled** to `is_fraud`:

- **Not every fraud is charged back** — tiny `card_testing` probes usually slip
  through (~12% dispute rate) while high-value CNP fraud is disputed ~82% of
  the time. Per-type probabilities live in [`ccsim/chargebacks.py`](ccsim/chargebacks.py).
- **Some chargebacks are not fraud** — a small fraction of legitimate charges
  are disputed as `friendly_fraud`, `product_not_received`,
  `product_not_as_described`, `duplicate_charge`, `subscription_canceled`, or
  `credit_not_processed`.

Fraudulent chargebacks use the reason `fraud_unauthorized`. This gives you a
realistic four-way overlap (fraud±, chargeback±) rather than a leaky duplicate
of the `is_fraud` label. Tune prevalence with `--legit-chargeback-rate` and
`--fraud-chargeback-multiplier` (or the matching fields in `config.py`).

## Install & run

```bash
cd cc_fraud_sim
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python simulate.py                      # uses defaults in config.py
python simulate.py --days 90 --seed 7   # override on the CLI
python simulate.py --help               # all options
```

## Output (written to `output/`)

- **`transactions.csv`** — the main deliverable. One row per transaction with
  `is_fraud` (0/1), `fraud_type`, `is_chargeback` (0/1) and
  `chargeback_reason`. Key columns:
  `transaction_id, timestamp, account_id, card_masked, bank_id, merchant_id,
  merchant_category, mcc, amount, channel, entry_mode, lat, lon,
  distance_from_home_km, is_international, is_fraud, fraud_type,
  is_chargeback, chargeback_reason`.
- `accounts.csv`, `banks.csv`, `merchants.csv`, `products.csv`,
  `fraudsters.csv` — reference dimensions for joins / feature engineering.
- `account_changes.csv` — logged contact-info changes (account-takeover
  precursor signal).

The transaction log only exposes a **masked** card number; the full (synthetic)
PAN lives only in `accounts.csv`.

## Tuning the dataset

Everything is controlled from [`config.py`](config.py) or the CLI: population
sizes, the simulation window, the legit transaction rate, subscription rate,
and the `compromise_rate` / `ato_rate` that set the overall fraud prevalence.
Runs are **reproducible** for a fixed `--seed`.

## Notes for model builders

- `fraud_type` is ground-truth metadata; drop it before training and predict
  `is_fraud`.
- The natural fraud rate is a few percent — expect class imbalance and use
  appropriate resampling / metrics (PR-AUC, recall at fixed precision).
- Useful engineered features to derive from the raw log: per-card transaction
  velocity (count in trailing 1h/24h), rolling amount statistics, time since
  previous transaction, distance/speed between consecutive transactions,
  merchant-category novelty, and night-time flags.

## Project layout

```
cc_fraud_sim/
├── config.py            # all tunable parameters
├── simulate.py          # CLI entry point
├── requirements.txt
└── ccsim/
    ├── entities.py      # dataclasses (Bank, Account, Merchant, ...)
    ├── populations.py   # builds the static world
    ├── legit.py         # legitimate spending engine
    ├── fraud.py         # fraud schemes
    ├── txn.py           # Transaction factory
    ├── simulation.py    # orchestrator + CSV writer
    └── utils.py         # geo / Luhn / timing helpers
```
