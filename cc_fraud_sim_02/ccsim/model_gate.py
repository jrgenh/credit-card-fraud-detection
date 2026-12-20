"""Fraud-model gate for the simulation.

Wraps the model trained in ``/fraud_model`` so the simulator can score each
transaction *in the loop* and decline the ones the model flags as fraud. The
gate is deliberately a thin adapter: it reuses the exact feature engineering,
scoring model and rules that were fitted offline, so "production" behaviour in
the simulation matches the model that was actually trained.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

# Locate the trained fraud model:  <project_root>/fraud_model
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
FRAUD_MODEL_DIR = os.path.join(_PROJECT_ROOT, "fraud_model")
if FRAUD_MODEL_DIR not in sys.path:
    sys.path.insert(0, FRAUD_MODEL_DIR)

from predict import FraudModel  # noqa: E402  (import after sys.path tweak)


def load_model() -> FraudModel:
    return FraudModel.load()


def _txns_frame(txns) -> pd.DataFrame:
    """Build a numerically-typed transaction frame the feature pipeline expects
    (Transaction.as_row() stringifies numbers, which the geo features can't use)."""
    return pd.DataFrame(
        {
            "transaction_id": [t.transaction_id for t in txns],
            "timestamp": [t.timestamp for t in txns],
            "account_id": [t.account_id for t in txns],
            "amount": [float(t.amount) for t in txns],
            "merchant_id": [t.merchant_id for t in txns],
            "merchant_category": [t.merchant_category for t in txns],
            "channel": [t.channel for t in txns],
            "entry_mode": [t.entry_mode for t in txns],
            "lat": [float(t.lat) for t in txns],
            "lon": [float(t.lon) for t in txns],
            "distance_from_home_km": [float(t.distance_from_home_km) for t in txns],
            "is_international": [int(t.is_international) for t in txns],
        }
    )


def _merchants_frame(merchants) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "merchant_id": [m.merchant_id for m in merchants],
            "risk": [float(m.risk) for m in merchants],
        }
    )


def score_transactions(fm: FraudModel, txns, merchants, account_changes):
    """Return a DataFrame (model_score, rule_fired, reject) aligned to ``txns``.

    ``account_changes`` is the list of change dicts emitted by the fraud engine
    (the account-takeover signal). Features are computed causally, so each
    transaction is scored using only information available up to its own time.
    """
    txn_df = _txns_frame(txns)
    mer_df = _merchants_frame(merchants)
    chg_df = pd.DataFrame(account_changes) if account_changes else None
    out = fm.predict(txn_df, mer_df, chg_df)
    return out.reset_index(drop=True)
