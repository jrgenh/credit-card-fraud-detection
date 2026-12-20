"""Generation of legitimate (non-fraudulent) spending behaviour."""

from __future__ import annotations

import math
import random
from datetime import timedelta

from .config_types import SimConfigProto
from .entities import Account, Merchant, Product, Transaction
from .txn import make_transaction
from .utils import jitter_coord, parse_date, random_time_of_day


def _poisson(lam: float, rng: random.Random) -> int:
    """Draw from a Poisson distribution (Knuth's algorithm)."""
    if lam <= 0:
        return 0
    l = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= l:
            return k - 1


def _entry_mode(channel: str, rng: random.Random) -> str:
    if channel == "online":
        return "ecommerce"
    return rng.choices(["chip", "contactless", "swipe"], weights=[0.6, 0.3, 0.1])[0]


def _pick_merchant(account: Account, merchants: list[Merchant],
                   by_id: dict[str, Merchant], rng: random.Random) -> Merchant:
    # Favour the cardholder's local, preferred merchants most of the time.
    if account.home_merchants and rng.random() < 0.6:
        return by_id[rng.choice(account.home_merchants)]
    pref = [m for m in merchants if m.category in account.preferred_categories]
    if pref and rng.random() < 0.8:
        return rng.choice(pref)
    return rng.choice(merchants)


def _amount_for(account: Account, merchant: Merchant,
                products_by_merchant: dict[str, list[Product]],
                rng: random.Random):
    prods = products_by_merchant.get(merchant.merchant_id)
    if prods and rng.random() < 0.7:
        p = rng.choice(prods)
        # Occasionally buy multiple units.
        qty = rng.choices([1, 2, 3], weights=[0.8, 0.15, 0.05])[0]
        return round(p.price * qty, 2), p.product_id
    # Fall back to the cardholder's personal spend distribution.
    amt = rng.lognormvariate(math.log(max(2.0, account.avg_amount)), 0.5)
    return round(amt, 2), None


def generate_legit_transactions(cfg: SimConfigProto, rng: random.Random,
                                accounts: list[Account],
                                merchants: list[Merchant],
                                products: list[Product]) -> list[Transaction]:
    by_id = {m.merchant_id: m for m in merchants}
    online_merchants = [m for m in merchants if m.channel in ("online", "both")]
    instore_merchants = [m for m in merchants if m.channel in ("in_store", "both")]
    products_by_merchant: dict[str, list[Product]] = {}
    for p in products:
        products_by_merchant.setdefault(p.merchant_id, []).append(p)

    start = parse_date(cfg.start_date)
    txns: list[Transaction] = []

    for account in accounts:
        # --- optional recurring subscriptions --------------------------------
        subs: list[tuple[Merchant, float, int]] = []
        if rng.random() < cfg.subscription_rate:
            for _ in range(rng.randint(1, 2)):
                sub_m = rng.choice([m for m in online_merchants
                                    if m.category in ("Streaming Service",
                                                      "Gaming/Digital",
                                                      "Online Marketplace")]
                                   or online_merchants)
                sub_amt = round(rng.choice([6.99, 9.99, 12.99, 14.99, 15.99, 29.99]), 2)
                sub_day = rng.randint(1, 28)
                subs.append((sub_m, sub_amt, sub_day))

        # --- optional legitimate travel window -------------------------------
        travel = None
        if rng.random() < 0.15:
            tcity = rng.choice(cfg.cities)
            t_start = rng.randint(0, max(0, cfg.days - 5))
            travel = (tcity, t_start, t_start + rng.randint(2, 5))

        # --- day-by-day spending --------------------------------------------
        for d in range(cfg.days):
            day = start + timedelta(days=d)

            # recurring subscription charges
            for sub_m, sub_amt, sub_day in subs:
                if day.day == sub_day:
                    when = random_time_of_day(day, rng)
                    txns.append(make_transaction(
                        account=account, merchant=sub_m, amount=sub_amt,
                        when=when, channel="online", entry_mode="ecommerce",
                        lat=account.home_lat, lon=account.home_lon))

            n = _poisson(account.daily_rate, rng)
            for _ in range(n):
                merchant = _pick_merchant(account, merchants, by_id, rng)
                # Decide channel consistent with merchant capabilities.
                if merchant.channel == "online":
                    channel = "online"
                elif merchant.channel == "in_store":
                    channel = "in_store"
                else:
                    channel = "online" if rng.random() < account.online_affinity else "in_store"

                amount, product_id = _amount_for(account, merchant,
                                                 products_by_merchant, rng)
                when = random_time_of_day(day, rng)

                if channel == "online":
                    lat, lon = account.home_lat, account.home_lon
                else:
                    # In a travel window the cardholder shops in another city.
                    if travel and travel[1] <= d <= travel[2]:
                        tcity = travel[0]
                        lat, lon = jitter_coord(tcity[2], tcity[3], rng, km=10)
                    else:
                        lat, lon = jitter_coord(merchant.lat, merchant.lon, rng, km=3)

                txns.append(make_transaction(
                    account=account, merchant=merchant, amount=amount,
                    when=when, channel=channel,
                    entry_mode=_entry_mode(channel, rng),
                    lat=lat, lon=lon, product_id=product_id))

    return txns
