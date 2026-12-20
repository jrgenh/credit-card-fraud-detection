"""Orchestrator: build the world, simulate, and write CSV outputs."""

from __future__ import annotations

import csv
import os
import random
from collections import Counter

from faker import Faker

from .chargebacks import assign_chargebacks
from .config_types import SimConfigProto
from .entities import TRANSACTION_FIELDS
from .fraud import generate_fraud_transactions
from .legit import generate_legit_transactions
from .populations import (build_accounts, build_banks, build_fraudsters,
                          build_merchants, build_products)


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_simulation(cfg: SimConfigProto, verbose: bool = True) -> dict:
    rng = random.Random(cfg.seed)
    faker = Faker()
    Faker.seed(cfg.seed)

    def log(msg):
        if verbose:
            print(msg)

    # --- populations ---------------------------------------------------------
    log("Building populations...")
    banks = build_banks(cfg, rng)
    merchants = build_merchants(cfg, rng, faker)
    products = build_products(cfg, rng, merchants)
    accounts = build_accounts(cfg, rng, faker, banks, merchants)
    fraudsters = build_fraudsters(cfg, rng, faker)
    log(f"  {len(banks)} banks, {len(accounts)} accounts, "
        f"{len(merchants)} merchants, {len(products)} products, "
        f"{len(fraudsters)} fraudsters")

    # --- transactions --------------------------------------------------------
    log("Simulating legitimate spending...")
    legit = generate_legit_transactions(cfg, rng, accounts, merchants, products)
    log(f"  {len(legit):,} legitimate transactions")

    log("Injecting fraud...")
    fraud, account_changes = generate_fraud_transactions(
        cfg, rng, accounts, merchants, products, fraudsters)
    log(f"  {len(fraud):,} fraudulent transactions "
        f"across {len(account_changes)} account-takeover events")

    # --- merge, sort, assign ids --------------------------------------------
    all_txns = legit + fraud
    all_txns.sort(key=lambda t: t.timestamp)
    for i, t in enumerate(all_txns, start=1):
        t.transaction_id = f"TXN{i:08d}"

    log("Assigning chargebacks...")
    assign_chargebacks(cfg, rng, all_txns)

    # --- write outputs -------------------------------------------------------
    os.makedirs(cfg.output_dir, exist_ok=True)

    _write_csv(os.path.join(cfg.output_dir, "transactions.csv"),
               TRANSACTION_FIELDS, [t.as_row() for t in all_txns])

    _write_csv(os.path.join(cfg.output_dir, "banks.csv"),
               ["bank_id", "name", "bin_prefix", "country"],
               [b.__dict__ for b in banks])

    _write_csv(os.path.join(cfg.output_dir, "merchants.csv"),
               ["merchant_id", "name", "category", "mcc", "city", "state",
                "lat", "lon", "channel", "risk"],
               [m.__dict__ for m in merchants])

    _write_csv(os.path.join(cfg.output_dir, "products.csv"),
               ["product_id", "name", "category", "price", "merchant_id"],
               [p.__dict__ for p in products])

    _write_csv(os.path.join(cfg.output_dir, "fraudsters.csv"),
               ["fraudster_id", "handle", "city", "state", "lat", "lon",
                "strategy"],
               [f.__dict__ for f in fraudsters])

    # Accounts: keep full PAN in the reference file (synthetic) but note that
    # the transaction log only ever exposes the masked card number.
    acct_fields = ["account_id", "bank_id", "first_name", "last_name", "email",
                   "phone", "street", "city", "state", "zip_code", "home_lat",
                   "home_lon", "pan", "card_masked", "card_expiry",
                   "credit_limit"]
    _write_csv(os.path.join(cfg.output_dir, "accounts.csv"), acct_fields,
               [{k: getattr(a, k) for k in acct_fields} for a in accounts])

    _write_csv(os.path.join(cfg.output_dir, "account_changes.csv"),
               ["account_id", "timestamp", "change_type", "old_email",
                "new_email", "channel", "is_suspicious"],
               account_changes)

    # --- summary -------------------------------------------------------------
    n_total = len(all_txns)
    n_fraud = sum(t.is_fraud for t in all_txns)
    by_type = Counter(t.fraud_type for t in all_txns if t.is_fraud)
    n_cb = sum(t.is_chargeback for t in all_txns)
    n_cb_fraud = sum(1 for t in all_txns if t.is_chargeback and t.is_fraud)
    n_cb_legit = n_cb - n_cb_fraud
    n_fraud_no_cb = sum(1 for t in all_txns if t.is_fraud and not t.is_chargeback)
    summary = {
        "total_transactions": n_total,
        "fraud_transactions": n_fraud,
        "fraud_rate": round(n_fraud / n_total, 5) if n_total else 0.0,
        "fraud_by_type": dict(by_type),
        "chargebacks": n_cb,
        "chargebacks_fraud": n_cb_fraud,
        "chargebacks_non_fraud": n_cb_legit,
        "fraud_without_chargeback": n_fraud_no_cb,
        "output_dir": os.path.abspath(cfg.output_dir),
    }

    if verbose:
        log("\n=== Simulation complete ===")
        log(f"Total transactions : {n_total:,}")
        log(f"Fraudulent         : {n_fraud:,} ({summary['fraud_rate']*100:.2f}%)")
        log("Fraud breakdown:")
        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
            log(f"  {k:22s} {v:,}")
        log(f"\nChargebacks        : {n_cb:,} "
            f"({n_cb_fraud:,} on fraud, {n_cb_legit:,} on legit)")
        log(f"Fraud w/o chargeback: {n_fraud_no_cb:,}")
        log(f"\nCSV files written to: {summary['output_dir']}")

    return summary
