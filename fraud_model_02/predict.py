"""
Score transactions with fraud_model_02 (two scorers + combiner + rules).

Usage (library):
    from predict import FraudModel
    fm = FraudModel.load()
    out = fm.predict(txns_df)
    #   columns: score_m1, score_m2, combined_score, rule_fired, reject

Usage (CLI):
    python predict.py <transactions.csv>
    -> writes scored_transactions.csv next to the input.

Only columns present in transactions.csv are required (no side tables).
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
    def __init__(self, m1, m2, combiner, rules):
        self.m1, self.m2 = m1, m2
        self.combiner, self.rules = combiner, rules

    @classmethod
    def load(cls, art_dir=ART):
        m1 = joblib.load(os.path.join(art_dir, "scoring_model_1.joblib"))
        m2 = joblib.load(os.path.join(art_dir, "scoring_model_2.joblib"))
        with open(os.path.join(art_dir, "combiner.json")) as f:
            combiner = json.load(f)
        with open(os.path.join(art_dir, "rules.json")) as f:
            rules = json.load(f)
        return cls(m1, m2, combiner, rules)

    def _combine(self, s1, s2):
        if self.combiner["method"] == "convex":
            a = self.combiner["alpha"]
            return a * s1 + (1 - a) * s2
        c0, c1 = self.combiner["coef"]
        z = self.combiner["intercept"] + c0 * s1 + c1 * s2
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, txns):
        X = build_features(txns)
        for c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype("category")
        s1 = self.m1.predict_proba(X)[:, 1]
        s2 = self.m2.predict_proba(X)[:, 1]
        combined = self._combine(s1, s2)
        fired = apply_rules(X.reset_index(drop=True), self.rules["active_rules"])
        reject = fired | (combined >= self.rules["model_threshold"])
        return pd.DataFrame(
            {"score_m1": s1, "score_m2": s2, "combined_score": combined,
             "rule_fired": fired, "reject": reject},
            index=txns.index,
        )


def main(argv):
    if not argv:
        print(__doc__)
        return
    txns = pd.read_csv(argv[0], parse_dates=["timestamp"])
    out = FraudModel.load().predict(txns)
    res = pd.concat([txns, out], axis=1)
    dst = os.path.join(os.path.dirname(os.path.abspath(argv[0])), "scored_transactions.csv")
    res.to_csv(dst, index=False)
    print(f"Wrote {dst}  |  rejected {out.reject.mean():.2%} of {len(out):,} txns")


if __name__ == "__main__":
    main(sys.argv[1:])
