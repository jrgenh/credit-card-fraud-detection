#!/usr/bin/env python3
"""Command-line entry point for the credit-card commerce/fraud simulator.

Examples
--------
    python simulate.py                       # defaults from config.py
    python simulate.py --accounts 2000 --days 90 --seed 7
    python simulate.py --output-dir data_v2  # write CSVs elsewhere
"""

from __future__ import annotations

import argparse

from config import SimConfig
from ccsim.simulation import run_simulation


def parse_args() -> argparse.Namespace:
    d = SimConfig()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--start-date", default=d.start_date, help="ISO date YYYY-MM-DD")
    p.add_argument("--days", type=int, default=d.days)
    p.add_argument("--accounts", type=int, default=d.n_accounts)
    p.add_argument("--banks", type=int, default=d.n_banks)
    p.add_argument("--merchants", type=int, default=d.n_merchants)
    p.add_argument("--products", type=int, default=d.n_products)
    p.add_argument("--fraudsters", type=int, default=d.n_fraudsters)
    p.add_argument("--compromise-rate", type=float, default=d.compromise_rate)
    p.add_argument("--ato-rate", type=float, default=d.ato_rate)
    p.add_argument("--legit-chargeback-rate", type=float,
                   default=d.legit_chargeback_rate,
                   help="fraction of legitimate txns that get disputed")
    p.add_argument("--fraud-chargeback-multiplier", type=float,
                   default=d.fraud_chargeback_multiplier,
                   help="scale on per-type fraud chargeback probabilities")
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cfg = SimConfig(
        seed=a.seed, start_date=a.start_date, days=a.days,
        n_accounts=a.accounts, n_banks=a.banks, n_merchants=a.merchants,
        n_products=a.products, n_fraudsters=a.fraudsters,
        compromise_rate=a.compromise_rate, ato_rate=a.ato_rate,
        legit_chargeback_rate=a.legit_chargeback_rate,
        fraud_chargeback_multiplier=a.fraud_chargeback_multiplier,
        output_dir=a.output_dir,
    )
    run_simulation(cfg, verbose=not a.quiet)


if __name__ == "__main__":
    main()
