"""
Score transactions with the trained fraud model and apply the rules system.

Usage (library):
    from predict import FraudModel
    fm = FraudModel.load()
    out = fm.predict(txns_df, merchants_df, account_changes_df)
    #   out columns: model_score, rule_fired, reject

Usage (CLI):
    python predict.py <transactions.csv> [merchants.csv] [account_changes.csv]
    -> writes scored_transactions.csv next to the input.
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

from features import CATEGORICAL_FEATURES, build_features
from train import apply_rules  # reuse the exact rule logic

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")


class FraudModel:
    def __init__(self, model, rules_cfg):
        self.model = model
        self.rules = rules_cfg

    @classmethod
    def load(cls, art_dir=ART):
        model = joblib.load(os.path.join(art_dir, "scoring_model.joblib"))
        with open(os.path.join(art_dir, "rules.json")) as f:
            rules_cfg = json.load(f)
        return cls(model, rules_cfg)

    def predict(self, txns, merchants=None, account_changes=None):
        X = build_features(txns, merchants, account_changes)
        for c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype("category")
        score = self.model.predict_proba(X)[:, 1]
        fired = apply_rules(X.reset_index(drop=True), self.rules["active_rules"])
        reject = fired | (score >= self.rules["model_threshold"])
        return pd.DataFrame(
            {"model_score": score, "rule_fired": fired, "reject": reject},
            index=txns.index,
        )


def main(argv):
    if not argv:
        print(__doc__)
        return
    txn_path = argv[0]
    txns = pd.read_csv(txn_path, parse_dates=["timestamp"])
    merchants = pd.read_csv(argv[1]) if len(argv) > 1 else None
    changes = pd.read_csv(argv[2], parse_dates=["timestamp"]) if len(argv) > 2 else None
    fm = FraudModel.load()
    out = fm.predict(txns, merchants, changes)
    res = pd.concat([txns, out], axis=1)
    dst = os.path.join(os.path.dirname(os.path.abspath(txn_path)), "scored_transactions.csv")
    res.to_csv(dst, index=False)
    print(f"Wrote {dst}  |  rejected {out.reject.mean():.2%} of {len(out):,} txns")


if __name__ == "__main__":
    main(sys.argv[1:])
