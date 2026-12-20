"""Central configuration for the credit-card commerce simulation.

Every knob that controls the *shape* of the generated data lives here so that a
data scientist can reproduce or reshape a dataset by editing a single file (or
overriding values on the command line via ``simulate.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    # --- reproducibility -----------------------------------------------------
    seed: int = 20260918

    # --- simulation window ---------------------------------------------------
    start_date: str = "2026-01-01"     # inclusive, ISO date
    days: int = 60                     # length of the simulated period

    # --- population sizes ----------------------------------------------------
    n_banks: int = 5
    n_accounts: int = 1000
    n_merchants: int = 60
    n_products: int = 300
    n_fraudsters: int = 20

    # --- legitimate spending behaviour --------------------------------------
    # Mean number of legitimate transactions per account per day. The actual
    # per-account rate is drawn around this value so cardholders differ.
    legit_txn_per_account_per_day: float = 0.9
    # Fraction of accounts that carry at least one recurring subscription.
    subscription_rate: float = 0.55

    # --- fraud volume --------------------------------------------------------
    # Fraction of accounts whose card gets compromised at some point.
    compromise_rate: float = 0.06
    # Fraction of accounts that suffer an account-takeover.
    ato_rate: float = 0.02

    # --- chargebacks ---------------------------------------------------------
    # Fraction of *legitimate* transactions that nonetheless get disputed
    # (friendly fraud, merchant error, goods not received). These become
    # chargebacks with is_fraud=0 -> not every chargeback is fraud.
    legit_chargeback_rate: float = 0.002
    # Global multiplier on the per-fraud-type chargeback probabilities defined
    # in ccsim/chargebacks.py. Kept < 1 on average -> not every fraud is
    # disputed / charged back.
    fraud_chargeback_multiplier: float = 1.0

    # --- output --------------------------------------------------------------
    output_dir: str = "output"

    # Cities used to anchor people/merchants to real coordinates so that
    # geographic fraud signals (distance-from-home, impossible travel) are
    # meaningful. (city, state, lat, lon)
    cities: list = field(default_factory=lambda: [
        ("New York", "NY", 40.7128, -74.0060),
        ("Los Angeles", "CA", 34.0522, -118.2437),
        ("Chicago", "IL", 41.8781, -87.6298),
        ("Houston", "TX", 29.7604, -95.3698),
        ("Phoenix", "AZ", 33.4484, -112.0740),
        ("Philadelphia", "PA", 39.9526, -75.1652),
        ("San Antonio", "TX", 29.4241, -98.4936),
        ("San Diego", "CA", 32.7157, -117.1611),
        ("Dallas", "TX", 32.7767, -96.7970),
        ("San Jose", "CA", 37.3382, -121.8863),
        ("Austin", "TX", 30.2672, -97.7431),
        ("Seattle", "WA", 47.6062, -122.3321),
        ("Denver", "CO", 39.7392, -104.9903),
        ("Boston", "MA", 42.3601, -71.0589),
        ("Atlanta", "GA", 33.7490, -84.3880),
        ("Miami", "FL", 25.7617, -80.1918),
        ("Minneapolis", "MN", 44.9778, -93.2650),
        ("Detroit", "MI", 42.3314, -83.0458),
        ("Portland", "OR", 45.5152, -122.6784),
        ("Las Vegas", "NV", 36.1699, -115.1398),
    ])

    # Foreign cities fraudsters may operate from (for card-not-present fraud).
    foreign_cities: list = field(default_factory=lambda: [
        ("London", "GB", 51.5074, -0.1278),
        ("Lagos", "NG", 6.5244, 3.3792),
        ("Kyiv", "UA", 50.4501, 30.5234),
        ("Bucharest", "RO", 44.4268, 26.1025),
        ("Sao Paulo", "BR", -23.5505, -46.6333),
        ("Manila", "PH", 14.5995, 120.9842),
        ("Moscow", "RU", 55.7558, 37.6173),
        ("Hong Kong", "HK", 22.3193, 114.1694),
    ])
