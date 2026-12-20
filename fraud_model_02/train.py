"""
Train fraud_model_02 -- a three-submodel fraud system on the COMBINED logs of
cc_fraud_sim and cc_fraud_sim_02 (transactions.csv only).

  Submodel 1 (M1, scorer): trained on is_chargeback only  -- the raw production
             signal. Same idea as fraud_model iteration 1.

  Submodel 2 (M2, scorer): trained on an AUGMENTED label -- a transaction is a
             positive if it charged back OR if M1 (cross-fitted, so it never
             scores its own training rows) gives it a high fraud probability.
             This recovers fraud that chargebacks miss -- crucial here because
             deploying M1 in cc_fraud_sim_02 declined 455 frauds that then never
             charged back, depleting the chargeback signal for exactly the modes
             M1 catches best. Available only from iteration 2 onward (needs M1
             scores).

  Submodel 3 (rules): decides approve/decline from the COMBINED score plus raw
             attributes; high-precision rules catch low-chargeback fraud modes.

The two scores are combined optimally (convex weight alpha vs. a logistic
stacker -- whichever wins on validation). Everything is evaluated against the
TRUE fraud label at FPR = 2% on a held-out (latest-in-time) test period.

Run:  python train.py
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from features import ALL_FEATURES, CATEGORICAL_FEATURES, build_features

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DS1 = os.path.join(ROOT, "cc_fraud_sim", "output", "transactions.csv")
DS2 = os.path.join(ROOT, "cc_fraud_sim_02", "output", "transactions.csv")
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)

TARGET_FPR = 0.02
SEED = 42
PSEUDO_TOP_FRAC = 0.01   # fraction of non-chargeback rows M1 flags as pseudo-fraud

# Only these columns are read from the logs; model_score/rule_fired/model_decision
# in ds2 are deliberately NOT used as features (ds1 lacks them -> train/serve skew).
SHARED_COLS = [
    "transaction_id", "timestamp", "account_id", "merchant_id",
    "merchant_category", "amount", "channel", "entry_mode", "lat", "lon",
    "distance_from_home_km", "is_international", "is_fraud", "fraud_type",
    "is_chargeback",
]


# --------------------------------------------------------------------------- #
def new_model():
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.15,
        categorical_features=[ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES],
        class_weight="balanced", random_state=SEED,
    )


def threshold_for_fpr(scores, y_true, target_fpr):
    neg = np.sort(scores[y_true == 0])[::-1]
    if len(neg) == 0:
        return np.inf
    k = min(max(int(np.floor(target_fpr * len(neg))), 0), len(neg) - 1)
    return neg[k] + 1e-12


def tpr_fpr(reject_mask, y_true):
    pos, neg = y_true == 1, y_true == 0
    return (float(reject_mask[pos].mean()) if pos.any() else 0.0,
            float(reject_mask[neg].mean()) if neg.any() else 0.0)


def tpr_at_fpr(scores, y_true, target_fpr):
    thr = threshold_for_fpr(scores, y_true, target_fpr)
    return tpr_fpr(scores >= thr, y_true)[0], thr


# ---- rules system (submodel 3), transactions-only --------------------------
def rule_masks(feat: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "card_testing": (feat["small_amount"] == 1) & (feat["n_txn_1h"] >= 2),
        "geo_impossible": feat["implied_speed_kmh"] > 900.0,
        "far_from_home": (feat["distance_from_home_km"] > 4000.0) & (feat["amount"] > 150.0),
        "cnp_high_value": (feat["entry_mode"].astype(str) == "ecommerce") & (feat["amount"] > 1500.0),
    }


def apply_rules(feat, active):
    fired = np.zeros(len(feat), dtype=bool)
    m = rule_masks(feat)
    for name in active:
        fired |= m[name].to_numpy()
    return fired


def tune_operating_point(scores, feat, y_true, target_fpr, free_eps=0.0005):
    """Design the rules system, then set the score threshold so the COMBINED
    (rules OR score) FPR == target_fpr (shared budget).

    Two-part rule selection:
      * Ultra-high-precision rules -- validation legit-firing rate <= free_eps --
        are ALWAYS kept: they cost ~no FPR budget and act as a stable safety
        floor if the ML scorer drifts in a later weekly retrain.
      * The remaining rules are added greedily only while they raise TPR within
        the FPR budget (a costly rule that forces the score threshold up can
        lower TPR, so it is rejected).
    """
    masks = rule_masks(feat)
    neg = y_true == 0
    all_rules = list(masks.keys())
    active: list[str] = [r for r in all_rules if masks[r].to_numpy()[neg].mean() <= free_eps]

    def eval_set(rules):
        fired = apply_rules(feat, rules)
        neg = y_true == 0
        rule_fpr = fired[neg].mean()
        remaining = target_fpr - rule_fpr
        if remaining <= 0:
            thr = np.inf
        else:
            elig = (~fired) & neg
            if elig.sum() == 0:
                thr = np.inf
            else:
                order = np.sort(scores[elig])[::-1]
                k = min(max(int(np.floor(remaining * neg.sum())), 0), len(order) - 1)
                thr = order[k] + 1e-12
        reject = fired | (scores >= thr)
        return (*tpr_fpr(reject, y_true), thr)

    base_tpr, _, thr = eval_set(active)
    improved = True
    while improved:
        improved = False
        best_gain, best_rule, best_thr = 0.0, None, thr
        for r in all_rules:
            if r in active:
                continue
            tpr, fpr, t = eval_set(active + [r])
            if fpr <= target_fpr + 1e-9 and tpr - base_tpr > best_gain + 1e-12:
                best_gain, best_rule, best_thr = tpr - base_tpr, r, t
        if best_rule:
            active.append(best_rule)
            base_tpr, _, thr = eval_set(active)
            best_thr = thr
            improved = True
    return active, float(thr)


# --------------------------------------------------------------------------- #
def load_combined():
    d1 = pd.read_csv(DS1, usecols=lambda c: c in SHARED_COLS, parse_dates=["timestamp"])
    d2 = pd.read_csv(DS2, usecols=lambda c: c in SHARED_COLS, parse_dates=["timestamp"])
    d1["source"], d2["source"] = "cc_fraud_sim", "cc_fraud_sim_02"
    df = pd.concat([d1, d2], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    print("Loading + combining the two transaction logs ...")
    df = load_combined()
    print(f"  {len(df):,} rows  |  fraud={df.is_fraud.mean():.3%}  "
          f"chargeback={df.is_chargeback.mean():.3%}")
    print(f"  ds1={ (df.source=='cc_fraud_sim').sum():,}  "
          f"ds2={ (df.source=='cc_fraud_sim_02').sum():,}")

    print("Building causal features (transactions-only) ...")
    X = build_features(df)
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")
    y_true = df.is_fraud.to_numpy().astype(int)
    y_cb = df.is_chargeback.to_numpy().astype(int)
    ts = df.timestamp

    q60, q80 = ts.quantile(0.60), ts.quantile(0.80)
    tr = (ts <= q60).to_numpy(); va = ((ts > q60) & (ts <= q80)).to_numpy(); te = (ts > q80).to_numpy()
    print(f"  train={tr.sum():,} valid={va.sum():,} test={te.sum():,} "
          f"(cutoffs {q60.date()} / {q80.date()})")

    Xtr = X.iloc[tr].reset_index(drop=True)

    # ---- Submodel 1: chargeback scorer -------------------------------------
    print("Training submodel 1 (M1, label=is_chargeback) ...")
    m1 = new_model().fit(Xtr, y_cb[tr])

    # ---- cross-fitted M1 scores on train -> augmented labels ---------------
    print("Cross-fitting M1 on train to build submodel-2 pseudo-labels ...")
    oof = np.zeros(tr.sum())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    ycb_tr = y_cb[tr]
    for a, b in skf.split(Xtr, ycb_tr):
        oof[b] = new_model().fit(Xtr.iloc[a], ycb_tr[a]).predict_proba(Xtr.iloc[b])[:, 1]
    non_cb = ycb_tr == 0
    tau = np.quantile(oof[non_cb], 1 - PSEUDO_TOP_FRAC)
    pseudo = (oof >= tau) & non_cb
    y2_tr = (ycb_tr == 1) | pseudo
    print(f"  chargeback positives={ycb_tr.sum():,}  + pseudo-positives={pseudo.sum():,}  "
          f"(tau={tau:.3f}) -> M2 positives={y2_tr.sum():,}")

    # ---- Submodel 2: augmented-label scorer --------------------------------
    print("Training submodel 2 (M2, label=chargeback OR high M1 score) ...")
    m2 = new_model().fit(Xtr, y2_tr.astype(int))

    # ---- score valid / test ------------------------------------------------
    s1_va, s1_te = m1.predict_proba(X.iloc[va])[:, 1], m1.predict_proba(X.iloc[te])[:, 1]
    s2_va, s2_te = m2.predict_proba(X.iloc[va])[:, 1], m2.predict_proba(X.iloc[te])[:, 1]
    yv, yt = y_true[va], y_true[te]

    # ---- optimally combine the two scores (tuned on VALID) -----------------
    print("Combining M1 + M2 scores (choosing method on validation) ...")
    # (a) convex weight alpha
    best_alpha, best_alpha_tpr = 1.0, -1.0
    for alpha in np.linspace(0, 1, 51):
        tpr, _ = tpr_at_fpr(alpha * s1_va + (1 - alpha) * s2_va, yv, TARGET_FPR)
        if tpr > best_alpha_tpr:
            best_alpha_tpr, best_alpha = tpr, alpha
    # (b) logistic stacker on [s1, s2]
    stk = LogisticRegression(max_iter=1000, C=1.0)
    stk.fit(np.c_[s1_va, s2_va], yv)
    stk_va = stk.predict_proba(np.c_[s1_va, s2_va])[:, 1]
    stk_tpr, _ = tpr_at_fpr(stk_va, yv, TARGET_FPR)

    if stk_tpr > best_alpha_tpr + 1e-9:
        combine = {"method": "logistic", "coef": stk.coef_[0].tolist(), "intercept": float(stk.intercept_[0])}
        comb_va = stk_va
        comb_te = stk.predict_proba(np.c_[s1_te, s2_te])[:, 1]
        print(f"  chosen: logistic stacker (valid TPR {stk_tpr:.3f} > alpha {best_alpha_tpr:.3f})")
    else:
        combine = {"method": "convex", "alpha": float(best_alpha)}
        comb_va = best_alpha * s1_va + (1 - best_alpha) * s2_va
        comb_te = best_alpha * s1_te + (1 - best_alpha) * s2_te
        print(f"  chosen: convex alpha={best_alpha:.2f} (valid TPR {best_alpha_tpr:.3f} >= stacker {stk_tpr:.3f})")

    # ---- report the ladder on TEST -----------------------------------------
    tpr_m1, thr_m1 = tpr_at_fpr(s1_va, yv, TARGET_FPR); tpr_m1_te = tpr_fpr(s1_te >= thr_m1, yt)
    tpr_m2, thr_m2 = tpr_at_fpr(s2_va, yv, TARGET_FPR); tpr_m2_te = tpr_fpr(s2_te >= thr_m2, yt)
    tpr_cb, thr_cb = tpr_at_fpr(comb_va, yv, TARGET_FPR); comb_te_pt = tpr_fpr(comb_te >= thr_cb, yt)

    Xva_f = X.iloc[va].reset_index(drop=True); Xte_f = X.iloc[te].reset_index(drop=True)
    active_rules, thr_final = tune_operating_point(comb_va, Xva_f, yv, TARGET_FPR)
    fired_te = apply_rules(Xte_f, active_rules)
    reject_te = fired_te | (comb_te >= thr_final)
    tpr_full, fpr_full = tpr_fpr(reject_te, yt)

    print("\n=== TEST results (TPR @ FPR=2%) ===")
    print(f"  M1 only              : {tpr_m1_te[0]:.3f}  (FPR {tpr_m1_te[1]:.3%})")
    print(f"  M2 only              : {tpr_m2_te[0]:.3f}  (FPR {tpr_m2_te[1]:.3%})")
    print(f"  M1+M2 combined       : {comb_te_pt[0]:.3f}  (FPR {comb_te_pt[1]:.3%})")
    print(f"  combined + rules     : {tpr_full:.3f}  (FPR {fpr_full:.3%})   rules={active_rules}")

    # per fraud-type recall on TEST
    ft = df.fraud_type.fillna("LEGIT").to_numpy()[te]
    by_type = {}
    for t in sorted(set(ft)):
        if t == "LEGIT":
            continue
        m = ft == t
        by_type[t] = {"n": int(m.sum()),
                      "recall_m1": float((s1_te >= thr_m1)[m].mean()),
                      "recall_combined_rules": float(reject_te[m].mean())}

    # ---- persist -----------------------------------------------------------
    joblib.dump(m1, os.path.join(ART, "scoring_model_1.joblib"))
    joblib.dump(m2, os.path.join(ART, "scoring_model_2.joblib"))
    with open(os.path.join(ART, "combiner.json"), "w") as f:
        json.dump(combine, f, indent=2)
    with open(os.path.join(ART, "rules.json"), "w") as f:
        json.dump({
            "target_fpr": TARGET_FPR, "model_threshold": thr_final,
            "active_rules": active_rules,
            "rule_definitions": {
                "card_testing": "small_amount==1 AND n_txn_1h>=2",
                "geo_impossible": "implied_speed_kmh>900",
                "far_from_home": "distance_from_home_km>4000 AND amount>150",
                "cnp_high_value": "entry_mode=='ecommerce' AND amount>1500",
            },
            "decision": "reject if (any active rule fires) OR (combined_score >= model_threshold)",
        }, f, indent=2)
    with open(os.path.join(ART, "feature_meta.json"), "w") as f:
        json.dump({"features": ALL_FEATURES, "categorical": CATEGORICAL_FEATURES,
                   "pseudo_top_frac": PSEUDO_TOP_FRAC}, f, indent=2)

    metrics = {
        "operating_point": {"target_fpr": TARGET_FPR},
        "test": {
            "m1_only": {"tpr": tpr_m1_te[0], "fpr": tpr_m1_te[1]},
            "m2_only": {"tpr": tpr_m2_te[0], "fpr": tpr_m2_te[1]},
            "combined": {"tpr": comb_te_pt[0], "fpr": comb_te_pt[1]},
            "combined_plus_rules": {"tpr": tpr_full, "fpr": fpr_full},
        },
        "combiner": combine,
        "active_rules": active_rules,
        "per_fraud_type_test": by_type,
        "split_cutoffs": {"train_end": str(q60), "valid_end": str(q80)},
        "n": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
        "labels": {
            "true_fraud_rate": float(y_true.mean()),
            "chargeback_rate": float(y_cb.mean()),
            "m2_pseudo_positives_train": int(pseudo.sum()),
            "m2_chargeback_positives_train": int(ycb_tr.sum()),
        },
    }
    with open(os.path.join(ART, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nPer-fraud-type recall on TEST (M1-only -> combined+rules):")
    for t, d in by_type.items():
        print(f"  {t:22s} n={d['n']:3d}  {d['recall_m1']:.2f} -> {d['recall_combined_rules']:.2f}")
    print("\nSaved artifacts to", ART)


if __name__ == "__main__":
    main()
