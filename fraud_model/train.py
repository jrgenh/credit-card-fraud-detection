"""
Train the two-submodel fraud system.

  Submodel 1  (scoring model): a gradient-boosted classifier trained ONLY on the
              chargeback label (is_chargeback). This mimics production, where the
              only trustworthy after-the-fact fraud signal is a chargeback.

  Submodel 2  (rules system):  decides which transactions are rejected using the
              model score AND raw transaction attributes. High-precision rules
              catch fraud modes that charge back rarely (e.g. card-testing),
              which the chargeback-trained scorer necessarily underweights.

Everything is evaluated against the TRUE fraud label (is_fraud) at a fixed
FPR = 2% operating point, on a strictly held-out (later-in-time) test period.

Run:  python train.py
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, build_features

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "cc_fraud_sim", "output")
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)

TARGET_FPR = 0.02
SEED = 42


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def threshold_for_fpr(scores, y_true, target_fpr):
    """Smallest score threshold whose FPR on legit txns is <= target_fpr."""
    neg = np.sort(scores[y_true == 0])[::-1]
    if len(neg) == 0:
        return np.inf
    k = int(np.floor(target_fpr * len(neg)))
    k = min(max(k, 0), len(neg) - 1)
    # threshold just above the k-th largest negative score => ~target_fpr FPR
    return neg[k] + 1e-12


def tpr_fpr(reject_mask, y_true):
    pos = y_true == 1
    neg = ~pos
    tpr = reject_mask[pos].mean() if pos.any() else 0.0
    fpr = reject_mask[neg].mean() if neg.any() else 0.0
    return float(tpr), float(fpr)


# --------------------------------------------------------------------------- #
# Rules system (submodel 2)
# --------------------------------------------------------------------------- #
# Each rule is a high-precision indicator of a fraud mode the chargeback-trained
# scorer tends to miss. A fired rule auto-escalates a transaction to "reject";
# the remaining FPR budget is spent by thresholding the model score.
def rule_masks(feat: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        # rapid tiny probes -> card testing (charges back only ~15% of the time)
        "card_testing": (feat["small_amount"] == 1) & (feat["n_txn_1h"] >= 2),
        # impossible travel between consecutive card-present txns
        "geo_impossible": feat["implied_speed_kmh"] > 900.0,
        # account-takeover: suspicious contact-info change shortly before a buy
        "ato_recent_change": (feat["susp_change_recent"] == 1) & (feat["amount"] > 100.0),
        # high-value card-not-present at a risky merchant
        "cnp_high_value": (feat["entry_mode"].astype(str) == "ecommerce")
        & (feat["amount"] > 1500.0)
        & (feat["merchant_risk"] > 0.45),
        # far-from-home spend spree
        "far_from_home": (feat["distance_from_home_km"] > 4000.0) & (feat["amount"] > 150.0),
    }


def apply_rules(feat, active_rules):
    fired = np.zeros(len(feat), dtype=bool)
    masks = rule_masks(feat)
    for name in active_rules:
        fired |= masks[name].to_numpy()
    return fired


def combined_decision(scores, feat, active_rules, model_threshold):
    fired = apply_rules(feat, active_rules)
    return fired | (scores >= model_threshold), fired


def tune_operating_point(scores, feat, y_true, target_fpr):
    """Greedily select rules that improve TPR@target_fpr, then set the model
    threshold so the COMBINED (rules OR score) FPR == target_fpr.

    Rule firing and the score threshold jointly respect the FPR budget: rules
    consume part of it, the score threshold spends the rest.
    """
    all_rules = list(rule_masks(feat).keys())
    active: list[str] = []

    def eval_set(rules):
        fired = apply_rules(feat, rules)
        neg = y_true == 0
        rule_fpr = fired[neg].mean()
        # remaining budget for the score threshold, over non-fired legit txns
        remaining = target_fpr - rule_fpr
        if remaining <= 0:
            thr = np.inf  # rules already exhaust the budget
        else:
            elig = (~fired) & neg
            if elig.sum() == 0:
                thr = np.inf
            else:
                order = np.sort(scores[elig])[::-1]
                k = int(np.floor(remaining * neg.sum()))  # budget in legit units
                k = min(max(k, 0), len(order) - 1)
                thr = order[k] + 1e-12
        reject = fired | (scores >= thr)
        tpr, fpr = tpr_fpr(reject, y_true)
        return tpr, fpr, thr

    base_tpr, _, base_thr = eval_set(active)
    best_thr = base_thr
    improved = True
    while improved:
        improved = False
        best_gain = 0.0
        best_rule = None
        for r in all_rules:
            if r in active:
                continue
            tpr, fpr, thr = eval_set(active + [r])
            if fpr <= target_fpr + 1e-9 and tpr > base_tpr + 1e-9:
                gain = tpr - base_tpr
                if gain > best_gain:
                    best_gain, best_rule, best_thr = gain, r, thr
        if best_rule is not None:
            active.append(best_rule)
            base_tpr, _, best_thr = eval_set(active)
            improved = True

    return active, float(best_thr)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("Loading data ...")
    txns = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["timestamp"])
    merchants = pd.read_csv(os.path.join(DATA, "merchants.csv"))
    changes = pd.read_csv(os.path.join(DATA, "account_changes.csv"), parse_dates=["timestamp"])
    txns = txns.sort_values("timestamp").reset_index(drop=True)

    print(f"  {len(txns):,} transactions | fraud={txns.is_fraud.mean():.3%} | "
          f"chargeback={txns.is_chargeback.mean():.3%}")

    print("Building causal features ...")
    X = build_features(txns, merchants, changes)
    y_true = txns["is_fraud"].to_numpy().astype(int)          # eval label (truth)
    y_cb = txns["is_chargeback"].to_numpy().astype(int)       # training label (weak proxy)
    ts = txns["timestamp"]

    # ---- temporal 60/20/20 split (no shuffling => no look-ahead leakage) ----
    q60, q80 = ts.quantile(0.60), ts.quantile(0.80)
    tr = (ts <= q60).to_numpy()
    va = ((ts > q60) & (ts <= q80)).to_numpy()
    te = (ts > q80).to_numpy()
    print(f"  train={tr.sum():,} valid={va.sum():,} test={te.sum():,}")
    print(f"  cutoffs: train<= {q60}  valid<= {q80}")

    # ---- Submodel 1: scoring model trained on CHARGEBACKS only --------------
    cat_idx = [ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")

    print("Training submodel 1 (scoring model, label=is_chargeback) ...")
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        categorical_features=cat_idx,
        class_weight="balanced",
        random_state=SEED,
    )
    model.fit(X.iloc[tr], y_cb[tr])

    def score(mask):
        return model.predict_proba(X.iloc[mask])[:, 1]

    s_va, s_te = score(va), score(te)

    # ---- Scoring-model-only baseline: threshold on truth @ FPR=2% -----------
    thr_only = threshold_for_fpr(s_va, y_true[va], TARGET_FPR)
    rej_te_only = s_te >= thr_only
    tpr_only, fpr_only = tpr_fpr(rej_te_only, y_true[te])
    print(f"\n[Scoring model only]  TEST TPR@FPR2% = {tpr_only:.3f}  (FPR={fpr_only:.3%})")

    # ---- Submodel 2: rules system, tuned on VALID ---------------------------
    print("Tuning submodel 2 (rules system) on validation ...")
    active_rules, thr_comb = tune_operating_point(s_va, X.iloc[va].reset_index(drop=True),
                                                  y_true[va], TARGET_FPR)
    print(f"  selected rules: {active_rules}")

    rej_te_comb, fired_te = combined_decision(
        s_te, X.iloc[te].reset_index(drop=True), active_rules, thr_comb)
    tpr_comb, fpr_comb = tpr_fpr(rej_te_comb, y_true[te])
    print(f"[Scoring + rules]     TEST TPR@FPR2% = {tpr_comb:.3f}  (FPR={fpr_comb:.3%})")

    # ---- per fraud-type recall on TEST (diagnostic) -------------------------
    ft = txns["fraud_type"].fillna("LEGIT").to_numpy()[te]
    by_type = {}
    for t in sorted(set(ft)):
        if t == "LEGIT":
            continue
        m = ft == t
        by_type[t] = {
            "n": int(m.sum()),
            "recall_score_only": float(rej_te_only[m].mean()),
            "recall_score_rules": float(rej_te_comb[m].mean()),
        }

    # ---- persist artifacts --------------------------------------------------
    joblib.dump(model, os.path.join(ART, "scoring_model.joblib"))
    rules_cfg = {
        "target_fpr": TARGET_FPR,
        "model_threshold": thr_comb,
        "active_rules": active_rules,
        "rule_definitions": {
            "card_testing": "small_amount==1 AND n_txn_1h>=2",
            "geo_impossible": "implied_speed_kmh>900",
            "ato_recent_change": "susp_change_recent==1 AND amount>100",
            "cnp_high_value": "entry_mode=='ecommerce' AND amount>1500 AND merchant_risk>0.45",
            "far_from_home": "distance_from_home_km>4000 AND amount>150",
        },
        "decision": "reject if (any active rule fires) OR (model_score >= model_threshold)",
    }
    with open(os.path.join(ART, "rules.json"), "w") as f:
        json.dump(rules_cfg, f, indent=2)
    with open(os.path.join(ART, "feature_meta.json"), "w") as f:
        json.dump({"features": ALL_FEATURES, "categorical": CATEGORICAL_FEATURES}, f, indent=2)

    metrics = {
        "operating_point": {"target_fpr": TARGET_FPR},
        "test": {
            "scoring_only": {"tpr": tpr_only, "fpr": fpr_only, "threshold": float(thr_only)},
            "scoring_plus_rules": {"tpr": tpr_comb, "fpr": fpr_comb},
        },
        "per_fraud_type_test": by_type,
        "split_cutoffs": {"train_end": str(q60), "valid_end": str(q80)},
        "n": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
        "labels": {
            "true_fraud_rate": float(y_true.mean()),
            "chargeback_rate": float(y_cb.mean()),
            "p_chargeback_given_fraud": float(y_cb[y_true == 1].mean()),
            "p_fraud_given_chargeback": float(y_true[y_cb == 1].mean()),
        },
    }
    with open(os.path.join(ART, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # feature importance via permutation-free gain proxy is not exposed by HGB;
    # save the config that fully reproduces scoring instead.
    print("\nSaved artifacts to", ART)
    print("\nPer-fraud-type recall on TEST (score-only -> score+rules):")
    for t, d in by_type.items():
        print(f"  {t:22s} n={d['n']:3d}  {d['recall_score_only']:.2f} -> {d['recall_score_rules']:.2f}")


if __name__ == "__main__":
    main()
