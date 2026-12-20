"""Assign chargebacks to transactions in a post-processing pass.

A chargeback is a cardholder-initiated dispute that reverses a charge. It is
deliberately only *loosely* coupled to ``is_fraud``:

  * Not every fraudulent transaction becomes a chargeback. Tiny card-testing
    probes in particular often go unnoticed and are never disputed; some fraud
    is written off or caught by other controls.
  * Some legitimate transactions ARE charged back -- "friendly fraud" (the
    cardholder disputes a charge they actually made), merchant errors,
    duplicate charges, cancelled subscriptions, or goods never received.

The result is a realistic label where ``is_chargeback`` and ``is_fraud`` overlap
strongly but not perfectly, which is exactly the messiness fraud models must
cope with.
"""

from __future__ import annotations

import random

from .config_types import SimConfigProto
from .entities import Transaction

# Probability that a fraudulent transaction of each type results in a
# chargeback (before the global cfg.fraud_chargeback_multiplier is applied).
FRAUD_CHARGEBACK_PROB = {
    "card_testing":         0.12,   # tiny probes usually slip through
    "card_testing_cashout": 0.75,
    "stolen_card_spree":    0.65,
    "account_takeover":     0.70,
    "geo_anomaly":          0.60,
    "cnp_high_value":       0.82,
}
DEFAULT_FRAUD_CHARGEBACK_PROB = 0.55

# Non-fraud dispute reasons and their relative weights.
LEGIT_CHARGEBACK_REASONS = [
    ("friendly_fraud",            0.35),   # cardholder disputes their own buy
    ("product_not_received",      0.25),
    ("product_not_as_described",  0.15),
    ("duplicate_charge",          0.12),
    ("subscription_canceled",     0.08),
    ("credit_not_processed",      0.05),
]


def assign_chargebacks(cfg: SimConfigProto, rng: random.Random,
                       txns: list[Transaction]) -> None:
    """Set ``is_chargeback`` / ``chargeback_reason`` on ``txns`` in place."""
    reasons = [r for r, _ in LEGIT_CHARGEBACK_REASONS]
    weights = [w for _, w in LEGIT_CHARGEBACK_REASONS]

    for t in txns:
        if t.is_fraud:
            base = FRAUD_CHARGEBACK_PROB.get(t.fraud_type,
                                             DEFAULT_FRAUD_CHARGEBACK_PROB)
            p = min(1.0, base * cfg.fraud_chargeback_multiplier)
            if rng.random() < p:
                t.is_chargeback = 1
                t.chargeback_reason = "fraud_unauthorized"
        else:
            if rng.random() < cfg.legit_chargeback_rate:
                t.is_chargeback = 1
                t.chargeback_reason = rng.choices(reasons, weights=weights)[0]
