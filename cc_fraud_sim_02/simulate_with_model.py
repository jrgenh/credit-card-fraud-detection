#!/usr/bin/env python3
"""Generate 60 MORE days of transactions with the trained fraud model in the loop.

This continues the economy simulated in ``../cc_fraud_sim`` (same banks,
accounts, merchants, products and fraudsters) into a new 60-day window, scores
every transaction with the model in ``../fraud_model`` and DECLINES the ones it
flags. Output (with model-decision columns) is written to ``output/``.

    python simulate_with_model.py
    python simulate_with_model.py --start-date 2026-03-02 --days 60 --activity-seed 7
"""
from __future__ import annotations

import argparse
import csv
import json
import os

from config import SimConfig
from ccsim.simulation_gated import run_simulation_gated

HERE = os.path.dirname(os.path.abspath(__file__))
PREV_OUTPUT = os.path.join(HERE, "..", "cc_fraud_sim", "output", "transactions.csv")

# The original run: start 2026-01-01, 60 days -> the new window starts 2026-03-02.
CONTINUATION_START = "2026-03-02"
ORIGINAL_POPULATION_SEED = SimConfig().seed  # 20260918 -> identical world


def _prev_txn_count() -> int:
    if not os.path.exists(PREV_OUTPUT):
        return 0
    with open(PREV_OUTPUT, newline="") as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)  # minus header


def main() -> None:
    d = SimConfig()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start-date", default=CONTINUATION_START)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--population-seed", type=int, default=ORIGINAL_POPULATION_SEED,
                   help="seed for banks/accounts/merchants (keep = original world)")
    p.add_argument("--activity-seed", type=int, default=20260302,
                   help="seed for the new transactions (change for a fresh period)")
    p.add_argument("--output-dir", default=os.path.join(HERE, "output"))
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    cfg = SimConfig(
        seed=a.population_seed,
        start_date=a.start_date,
        days=a.days,
        output_dir=a.output_dir,
    )
    id_offset = _prev_txn_count()
    summary = run_simulation_gated(
        cfg,
        population_seed=a.population_seed,
        activity_seed=a.activity_seed,
        id_offset=id_offset,
        verbose=not a.quiet,
    )
    with open(os.path.join(a.output_dir, "simulation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
