"""
Causal feature engineering for the credit-card fraud model.

Every feature for a given transaction is computed using ONLY information that
would have been available at (or before) that transaction's timestamp for the
account/card in question. This prevents label/temporal leakage so that the
offline TPR@FPR estimates are honest with respect to production behaviour.

The same function is used at training time and at scoring time, so the feature
definitions can never drift between the two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---- numeric + categorical feature contracts ------------------------------
NUMERIC_FEATURES = [
    "log_amount",
    "amount",
    "amount_z",             # amount vs account's own prior spend (expanding, causal)
    "small_amount",         # probing flag (< $5)
    "gap_sec_log",          # time since account's previous txn (velocity)
    "n_txn_1h",             # account txns in trailing 1h (excl. current)
    "n_txn_24h",            # account txns in trailing 24h (excl. current)
    "amt_sum_1h",           # account amount spent in trailing 1h
    "amt_sum_24h",          # account amount spent in trailing 24h
    "distance_from_home_km",
    "implied_speed_kmh",    # geo impossible-travel signal
    "is_international",
    "merchant_risk",
    "hour",
    "dow",
    "is_night",
    "new_merchant",         # first time this account uses this merchant
    "account_txn_index",    # account tenure / activity count so far
    "susp_change_recent",   # suspicious account change (ATO) in prior 7 days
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


def build_features(
    txns: pd.DataFrame,
    merchants: pd.DataFrame | None = None,
    account_changes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of ALL_FEATURES aligned to ``txns`` order.

    ``txns`` must contain the raw transaction columns. ``merchants`` and
    ``account_changes`` are optional reference tables; missing signals degrade
    gracefully to neutral defaults.
    """
    df = txns.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["_row"] = np.arange(len(df))  # preserve caller ordering
    df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)

    out = pd.DataFrame(index=df.index)

    # --- amount ---
    amt = df["amount"].astype(float)
    out["amount"] = amt
    out["log_amount"] = np.log1p(amt)
    out["small_amount"] = (amt < 5.0).astype(int)

    g = df.groupby("account_id", sort=False)

    # amount z-score vs the account's OWN prior history (expanding, shifted)
    prior_mean = g["amount"].apply(lambda s: s.shift().expanding().mean()).reset_index(level=0, drop=True)
    prior_std = g["amount"].apply(lambda s: s.shift().expanding().std()).reset_index(level=0, drop=True)
    out["amount_z"] = ((amt - prior_mean) / prior_std.replace(0, np.nan)).fillna(0.0)

    # --- velocity: gap since previous account txn ---
    gap = g["timestamp"].diff().dt.total_seconds()
    out["gap_sec_log"] = np.log1p(gap.fillna(7 * 24 * 3600))  # first txn -> "long ago"

    # --- trailing time-window counts / sums per account (causal, excl. current) ---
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
            # window [j, i): strictly prior transactions
            c1[i] = i - j1
            c24[i] = i - j24
            u1[i] = av[j1:i].sum()
            u24[i] = av[j24:i].sum()
        n1h.extend(c1); n24h.extend(c24); s1h.extend(u1); s24h.extend(u24)
    out["n_txn_1h"] = n1h
    out["n_txn_24h"] = n24h
    out["amt_sum_1h"] = s1h
    out["amt_sum_24h"] = s24h

    # --- geo: implied travel speed between consecutive account txns ---
    prev_lat = g["lat"].shift()
    prev_lon = g["lon"].shift()
    step_km = _haversine(prev_lat, prev_lon, df["lat"], df["lon"])
    hours = (gap / 3600.0)
    out["implied_speed_kmh"] = (step_km / hours.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["implied_speed_kmh"] = out["implied_speed_kmh"].clip(upper=5000.0)

    out["distance_from_home_km"] = df["distance_from_home_km"].astype(float)
    out["is_international"] = df["is_international"].astype(int)

    # --- merchant risk ---
    if merchants is not None and "risk" in merchants.columns:
        risk_map = merchants.set_index("merchant_id")["risk"].to_dict()
        out["merchant_risk"] = df["merchant_id"].map(risk_map).astype(float).fillna(merchants["risk"].median())
    else:
        out["merchant_risk"] = 0.3

    # --- time of day ---
    out["hour"] = df["timestamp"].dt.hour
    out["dow"] = df["timestamp"].dt.dayofweek
    out["is_night"] = df["timestamp"].dt.hour.isin(range(0, 6)).astype(int)

    # --- new merchant for account (first ever use) ---
    out["new_merchant"] = (~df.duplicated(["account_id", "merchant_id"])).astype(int)

    # --- account tenure / activity index ---
    out["account_txn_index"] = g.cumcount()

    # --- ATO signal: suspicious account change in the prior 7 days ---
    susp = np.zeros(len(df), dtype=int)
    if account_changes is not None and len(account_changes):
        ac = account_changes.copy()
        ac["timestamp"] = pd.to_datetime(ac["timestamp"])
        if "is_suspicious" in ac.columns:
            ac = ac[ac["is_suspicious"].astype(str).isin(["1", "True", "true"])]
        chg = {a: np.sort(s.values) for a, s in ac.groupby("account_id")["timestamp"]}
        acc = df["account_id"].to_numpy()
        tss = df["timestamp"].to_numpy(dtype="datetime64[s]")
        win = np.timedelta64(7 * 24 * 3600, "s")
        for i in range(len(df)):
            times = chg.get(acc[i])
            if times is None:
                continue
            t = tss[i]
            times = times.astype("datetime64[s]")
            if np.any((times <= t) & (times >= t - win)):
                susp[i] = 1
    out["susp_change_recent"] = susp

    # --- categoricals ---
    out["channel"] = df["channel"].astype("category")
    out["entry_mode"] = df["entry_mode"].astype("category")
    out["merchant_category"] = df["merchant_category"].astype("category")

    # restore caller order
    out["_row"] = df["_row"].values
    out = out.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    return out[ALL_FEATURES]
