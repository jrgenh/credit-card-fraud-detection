"""Typing shim so the package can annotate the config without importing the
root-level ``config`` module (which keeps ``ccsim`` importable on its own)."""

from __future__ import annotations

from typing import Protocol


class SimConfigProto(Protocol):
    seed: int
    start_date: str
    days: int
    n_banks: int
    n_accounts: int
    n_merchants: int
    n_products: int
    n_fraudsters: int
    legit_txn_per_account_per_day: float
    subscription_rate: float
    compromise_rate: float
    ato_rate: float
    legit_chargeback_rate: float
    fraud_chargeback_multiplier: float
    output_dir: str
    cities: list
    foreign_cities: list
