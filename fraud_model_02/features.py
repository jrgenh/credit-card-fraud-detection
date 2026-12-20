"""
Causal feature engineering for fraud_model_02.

This iteration is trained on the TRANSACTION LOGS ONLY (cc_fraud_sim and
cc_fraud_sim_02 transactions.csv). No side reference tables are used, so the two
signals the first model drew from them -- merchant risk (merchants.csv) and the
suspicious-account-change/ATO flag (account_changes.csv) -- are intentionally
dropped. Everything below is derived from columns present in transactions.csv.

As before, every feature for a transaction uses ONLY information available at or
before that transaction's timestamp for the same account (causal), so offline
TPR@FPR estimates reflect production behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "log_amount",
    "amount",
    "amount_z",             # amount vs the account's own prior spend (causal)
    "small_amount",         # probing flag (< $5)
    "gap_sec_log",          # time since account's previous txn (velocity)
    "n_txn_1h",             # account txns in trailing 1h (excl. current)
    "n_txn_24h",            # account txns in trailing 24h (excl. current)
    "amt_sum_1h",           # account spend in trailing 1h
    "amt_sum_24h",          # account spend in trailing 24h
    "distance_from_home_km",
    "implied_speed_kmh",    # impossible-travel signal
    "is_international",
    "hour",
    "dow",
    "is_night",
    "new_merchant",         # first time this account uses this merchant
    "account_txn_index",    # account activity count so far (tenure)
]
CATEGORICAL_FEATURES = ["channel", "entry_mode", "merchant_category"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EARTH_R_KM = 6371.0


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_features(txns: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of ALL_FEATURES aligned to ``txns`` order, using only
    columns available in transactions.csv."""
    df = txns.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["_row"] = np.arange(len(df))
    df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)

    out = pd.DataFrame(index=df.index)

    amt = df["amount"].astype(float)
    out["amount"] = amt
    out["log_amount"] = np.log1p(amt)
    out["small_amount"] = (amt < 5.0).astype(int)

    g = df.groupby("account_id", sort=False)

    prior_mean = g["amount"].apply(lambda s: s.shift().expanding().mean()).reset_index(level=0, drop=True)
    prior_std = g["amount"].apply(lambda s: s.shift().expanding().std()).reset_index(level=0, drop=True)
    out["amount_z"] = ((amt - prior_mean) / prior_std.replace(0, np.nan)).fillna(0.0)

    gap = g["timestamp"].diff().dt.total_seconds()
    out["gap_sec_log"] = np.log1p(gap.fillna(7 * 24 * 3600))

    n1h, n24h, s1h, s24h = [], [], [], []
    for _, grp in g:
        ts = grp["timestamp"].to_numpy(dtype="datetime64[s]").astype("int64")
        av = grp["amount"].to_numpy(dtype=float)
        m = len(grp)
        c1 = np.zeros(m); c24 = np.zeros(m); u1 = np.zeros(m); u24 = np.zeros(m)
        j1 = 0; j24 = 0
        for i in range(m):
            t = ts[i]
            while ts[j1] < t - 3600:
                j1 += 1
            while ts[j24] < t - 86400:
                j24 += 1
            c1[i] = i - j1
            c24[i] = i - j24
            u1[i] = av[j1:i].sum()
            u24[i] = av[j24:i].sum()
        n1h.extend(c1); n24h.extend(c24); s1h.extend(u1); s24h.extend(u24)
    out["n_txn_1h"] = n1h
    out["n_txn_24h"] = n24h
    out["amt_sum_1h"] = s1h
    out["amt_sum_24h"] = s24h

    prev_lat = g["lat"].shift()
    prev_lon = g["lon"].shift()
    step_km = _haversine(prev_lat, prev_lon, df["lat"].astype(float), df["lon"].astype(float))
    hours = gap / 3600.0
    spd = (step_km / hours.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["implied_speed_kmh"] = spd.clip(upper=5000.0)

    out["distance_from_home_km"] = df["distance_from_home_km"].astype(float)
    out["is_international"] = df["is_international"].astype(int)

    out["hour"] = df["timestamp"].dt.hour
    out["dow"] = df["timestamp"].dt.dayofweek
    out["is_night"] = df["timestamp"].dt.hour.isin(range(0, 6)).astype(int)

    out["new_merchant"] = (~df.duplicated(["account_id", "merchant_id"])).astype(int)
    out["account_txn_index"] = g.cumcount()

    out["channel"] = df["channel"].astype("category")
    out["entry_mode"] = df["entry_mode"].astype("category")
    out["merchant_category"] = df["merchant_category"].astype("category")

    out["_row"] = df["_row"].values
    out = out.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    return out[ALL_FEATURES]
