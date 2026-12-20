"""Orchestrator variant that runs the simulation with the trained fraud model
*in the loop*.

Difference from ``simulation.run_simulation``:

  * The world (banks, accounts, merchants, products, fraudsters) is rebuilt with
    the ORIGINAL population seed, so cc_fraud_sim_02 is a genuine continuation of
    the same economy the model was trained on.
  * Transactions are generated for a NEW 60-day window with a fresh activity
    seed, so the period is new rather than a replay.
  * Every transaction is scored by the fraud model. Transactions the model
    flags are DECLINED (``model_decision = "rejected"``). A declined charge never
    settles, so it can never become a chargeback -- this is how a production
    model reduces fraud losses / chargebacks.
  * The output transactions.csv gains three columns: ``model_score``,
    ``rule_fired`` and ``model_decision``.
"""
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
from .model_gate import load_model, score_transactions
from .populations import (build_accounts, build_banks, build_fraudsters,
                          build_merchants, build_products)

EXTRA_FIELDS = ["model_score", "rule_fired", "model_decision"]
GATED_TRANSACTION_FIELDS = TRANSACTION_FIELDS + EXTRA_FIELDS


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run_simulation_gated(
    cfg: SimConfigProto,
    population_seed: int,
    activity_seed: int,
    id_offset: int = 0,
    verbose: bool = True,
) -> dict:
    faker = Faker()

    def log(msg):
        if verbose:
            print(msg)

    # --- world: rebuilt with the ORIGINAL seed => same economy as training ---
    log("Rebuilding the world (original population seed) ...")
    pop_rng = random.Random(population_seed)
    Faker.seed(population_seed)
    banks = build_banks(cfg, pop_rng)
    merchants = build_merchants(cfg, pop_rng, faker)
    products = build_products(cfg, pop_rng, merchants)
    accounts = build_accounts(cfg, pop_rng, faker, banks, merchants)
    fraudsters = build_fraudsters(cfg, pop_rng, faker)
    log(f"  {len(banks)} banks, {len(accounts)} accounts, {len(merchants)} "
        f"merchants, {len(products)} products, {len(fraudsters)} fraudsters")

    # --- new activity window with a fresh seed -------------------------------
    log(f"Simulating {cfg.days} new days from {cfg.start_date} "
        f"(activity seed {activity_seed}) ...")
    act_rng = random.Random(activity_seed)
    Faker.seed(activity_seed)
    legit = generate_legit_transactions(cfg, act_rng, accounts, merchants, products)
    log(f"  {len(legit):,} legitimate transactions")
    fraud, account_changes = generate_fraud_transactions(
        cfg, act_rng, accounts, merchants, products, fraudsters)
    log(f"  {len(fraud):,} fraudulent transactions, "
        f"{len(account_changes)} account-change events")

    all_txns = legit + fraud
    all_txns.sort(key=lambda t: t.timestamp)
    for i, t in enumerate(all_txns, start=1):
        t.transaction_id = f"TXN{id_offset + i:08d}"

    # --- fraud model in the loop --------------------------------------------
    log("Scoring transactions with the trained fraud model ...")
    fm = load_model()
    scored = score_transactions(fm, all_txns, merchants, account_changes)
    for t, (_, r) in zip(all_txns, scored.iterrows()):
        t.model_score = float(r["model_score"])
        t.rule_fired = int(bool(r["rule_fired"]))
        t.model_decision = "rejected" if bool(r["reject"]) else "approved"

    approved = [t for t in all_txns if t.model_decision == "approved"]
    rejected = [t for t in all_txns if t.model_decision == "rejected"]
    log(f"  approved {len(approved):,} | rejected {len(rejected):,} "
        f"({len(rejected)/len(all_txns):.2%})")

    # --- chargebacks: only APPROVED (settled) charges can be disputed --------
    log("Assigning chargebacks (approved transactions only) ...")
    assign_chargebacks(cfg, act_rng, approved)
    # rejected txns keep is_chargeback = 0 (declined, never settled)

    # --- write outputs -------------------------------------------------------
    os.makedirs(cfg.output_dir, exist_ok=True)

    def row(t):
        d = t.as_row()
        d["model_score"] = f"{t.model_score:.6f}"
        d["rule_fired"] = t.rule_fired
        d["model_decision"] = t.model_decision
        return d

    _write_csv(os.path.join(cfg.output_dir, "transactions.csv"),
               GATED_TRANSACTION_FIELDS, [row(t) for t in all_txns])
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
               ["fraudster_id", "handle", "city", "state", "lat", "lon", "strategy"],
               [f.__dict__ for f in fraudsters])
    acct_fields = ["account_id", "bank_id", "first_name", "last_name", "email",
                   "phone", "street", "city", "state", "zip_code", "home_lat",
                   "home_lon", "pan", "card_masked", "card_expiry", "credit_limit"]
    _write_csv(os.path.join(cfg.output_dir, "accounts.csv"), acct_fields,
               [{k: getattr(a, k) for k in acct_fields} for a in accounts])
    _write_csv(os.path.join(cfg.output_dir, "account_changes.csv"),
               ["account_id", "timestamp", "change_type", "old_email",
                "new_email", "channel", "is_suspicious"],
               account_changes)

    # --- summary + counterfactual impact ------------------------------------
    n = len(all_txns)
    n_fraud = sum(t.is_fraud for t in all_txns)
    fraud_rejected = sum(1 for t in all_txns if t.is_fraud and t.model_decision == "rejected")
    legit_rejected = sum(1 for t in all_txns if not t.is_fraud and t.model_decision == "rejected")
    n_legit = n - n_fraud
    cb = sum(t.is_chargeback for t in all_txns)
    cb_fraud = sum(1 for t in all_txns if t.is_chargeback and t.is_fraud)

    # what chargebacks WOULD have occurred without the gate (counterfactual):
    # re-run chargeback assignment on the full set with a throwaway RNG.
    import copy
    shadow = copy.deepcopy(all_txns)
    for t in shadow:
        t.is_chargeback = 0
        t.chargeback_reason = ""
    assign_chargebacks(cfg, random.Random(activity_seed), shadow)
    cb_no_model = sum(t.is_chargeback for t in shadow)

    summary = {
        "total_transactions": n,
        "fraud_transactions": n_fraud,
        "fraud_rate": round(n_fraud / n, 5) if n else 0.0,
        "rejected_total": len(rejected),
        "reject_rate": round(len(rejected) / n, 5) if n else 0.0,
        "fraud_caught": fraud_rejected,
        "fraud_recall": round(fraud_rejected / n_fraud, 4) if n_fraud else 0.0,
        "legit_declined": legit_rejected,
        "false_positive_rate": round(legit_rejected / n_legit, 5) if n_legit else 0.0,
        "chargebacks_with_model": cb,
        "chargebacks_without_model": cb_no_model,
        "chargebacks_prevented": cb_no_model - cb,
        "chargeback_reduction": round(1 - cb / cb_no_model, 4) if cb_no_model else 0.0,
        "fraud_by_type": dict(Counter(t.fraud_type for t in all_txns if t.is_fraud)),
        "output_dir": os.path.abspath(cfg.output_dir),
    }

    if verbose:
        log("\n=== Gated simulation complete ===")
        log(f"Total transactions : {n:,}  (fraud {n_fraud:,} = {summary['fraud_rate']*100:.2f}%)")
        log(f"Rejected by model  : {len(rejected):,} ({summary['reject_rate']*100:.2f}%)")
        log(f"  fraud caught     : {fraud_rejected:,}/{n_fraud:,} "
            f"(recall {summary['fraud_recall']*100:.1f}%)")
        log(f"  legit declined   : {legit_rejected:,}/{n_legit:,} "
            f"(FPR {summary['false_positive_rate']*100:.2f}%)")
        log(f"Chargebacks        : {cb:,} with model vs {cb_no_model:,} without "
            f"-> {summary['chargebacks_prevented']:,} prevented "
            f"({summary['chargeback_reduction']*100:.1f}% reduction)")
        log(f"\nCSV files written to: {summary['output_dir']}")

    return summary
