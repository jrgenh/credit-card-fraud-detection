"""Fraud schemes.

Every function here produces *labelled* fraudulent transactions (is_fraud=1)
attached to a compromised victim account, operated by a fraudster. The schemes
are designed so that classic fraud signals are present but *not* trivially
separable from legitimate behaviour:

  * card_testing      -- probing with many tiny high-velocity authorisations,
                         optionally followed by a large "cash-out".
  * stolen_card_spree -- a rapid burst of mid/large purchases far from home.
  * account_takeover  -- contact details changed, then high-value CNP orders.
  * geo_anomaly       -- two transactions whose separation implies impossible
                         travel.
  * cnp_high_value    -- large card-not-present buys at high-risk merchants.
"""

from __future__ import annotations

import random
from datetime import timedelta

from .config_types import SimConfigProto
from .entities import Account, Fraudster, Merchant, Product, Transaction
from .txn import make_transaction
from .utils import jitter_coord, parse_date, random_time_of_day


def _merchants_in(categories, merchants, rng, channel=None):
    pool = [m for m in merchants if m.category in categories
            and (channel is None or m.channel in (channel, "both"))]
    return pool or merchants


def _fraud_loc(fraudster: Fraudster, rng: random.Random):
    return jitter_coord(fraudster.lat, fraudster.lon, rng, km=15)


class FraudEngine:
    HIGH_VALUE_CATS = ["Electronics", "Jewelry", "Airline", "Online Marketplace"]
    ONLINE_CATS = ["Online Marketplace", "Gaming/Digital", "Streaming Service",
                   "Electronics"]

    def __init__(self, cfg: SimConfigProto, rng: random.Random,
                 merchants: list[Merchant], products: list[Product]):
        self.cfg = cfg
        self.rng = rng
        self.merchants = merchants
        self.start = parse_date(cfg.start_date)
        self.foreign_names = {c[0] for c in cfg.foreign_cities}
        self.products_by_merchant: dict[str, list[Product]] = {}
        for p in products:
            self.products_by_merchant.setdefault(p.merchant_id, []).append(p)
        # Records of contact-info changes (account-takeover signal).
        self.account_changes: list[dict] = []

    def _intl(self, fraudster: Fraudster) -> int:
        return 1 if fraudster.city in self.foreign_names else 0

    def _random_moment(self):
        d = self.rng.randint(0, max(0, self.cfg.days - 1))
        day = self.start + timedelta(days=d)
        # Fraud skews toward off-hours but not exclusively.
        return random_time_of_day(day, self.rng, night=self.rng.random() < 0.5)

    # --- individual schemes -------------------------------------------------

    def card_testing(self, victim, fraudster) -> list[Transaction]:
        out = []
        t = self._random_moment()
        pool = _merchants_in(self.ONLINE_CATS, self.merchants, self.rng, "online")
        lat, lon = _fraud_loc(fraudster, self.rng)
        n_probe = self.rng.randint(4, 12)
        for _ in range(n_probe):
            m = self.rng.choice(pool)
            amt = round(self.rng.uniform(0.20, 4.99), 2)   # tiny probe amounts
            out.append(make_transaction(
                account=victim, merchant=m, amount=amt, when=t,
                channel="online", entry_mode="ecommerce", lat=lat, lon=lon,
                is_fraud=1, fraud_type="card_testing",
                is_international=self._intl(fraudster)))
            t = t + timedelta(seconds=self.rng.randint(15, 120))  # high velocity
        # Once a probe "succeeds", cash out with a big purchase.
        if self.rng.random() < 0.6:
            m = self.rng.choice(_merchants_in(self.HIGH_VALUE_CATS,
                                              self.merchants, self.rng, "online"))
            amt = round(self.rng.uniform(200, 1500), 2)
            t = t + timedelta(minutes=self.rng.randint(2, 40))
            out.append(make_transaction(
                account=victim, merchant=m, amount=amt, when=t,
                channel="online", entry_mode="ecommerce", lat=lat, lon=lon,
                is_fraud=1, fraud_type="card_testing_cashout",
                is_international=self._intl(fraudster)))
        return out

    def stolen_card_spree(self, victim, fraudster) -> list[Transaction]:
        out = []
        t = self._random_moment()
        n = self.rng.randint(5, 15)
        for _ in range(n):
            m = self.rng.choice(self.merchants)
            if m.channel == "online":
                channel, entry, lat, lon = "online", "ecommerce", *(_fraud_loc(fraudster, self.rng))
            else:
                # Counterfeit card used in person near the fraudster.
                channel, entry = "in_store", self.rng.choice(["swipe", "chip"])
                lat, lon = _fraud_loc(fraudster, self.rng)
            amt = round(self.rng.uniform(40, 900), 2)
            out.append(make_transaction(
                account=victim, merchant=m, amount=amt, when=t,
                channel=channel, entry_mode=entry, lat=lat, lon=lon,
                is_fraud=1, fraud_type="stolen_card_spree",
                is_international=self._intl(fraudster)))
            t = t + timedelta(minutes=self.rng.randint(3, 90))
        return out

    def account_takeover(self, victim, fraudster) -> list[Transaction]:
        out = []
        change_time = self._random_moment()
        # Log the contact-info change: a strong precursor signal.
        self.account_changes.append({
            "account_id": victim.account_id,
            "timestamp": change_time.strftime("%Y-%m-%d %H:%M:%S"),
            "change_type": self.rng.choice(["email", "phone", "email+phone",
                                            "password+email"]),
            "old_email": victim.email,
            "new_email": f"{fraudster.handle}@{self.rng.choice(['mail.com','proton.me','gmx.net'])}",
            "channel": "online",
            "is_suspicious": 1,
        })
        # High-value online orders shortly after takeover.
        lat, lon = _fraud_loc(fraudster, self.rng)
        t = change_time + timedelta(minutes=self.rng.randint(10, 240))
        for _ in range(self.rng.randint(2, 6)):
            m = self.rng.choice(_merchants_in(self.HIGH_VALUE_CATS,
                                              self.merchants, self.rng, "online"))
            amt = round(self.rng.uniform(150, 2500), 2)
            out.append(make_transaction(
                account=victim, merchant=m, amount=amt, when=t,
                channel="online", entry_mode="ecommerce", lat=lat, lon=lon,
                is_fraud=1, fraud_type="account_takeover",
                is_international=self._intl(fraudster)))
            t = t + timedelta(minutes=self.rng.randint(5, 120))
        return out

    def geo_anomaly(self, victim, fraudster) -> list[Transaction]:
        out = []
        t = self._random_moment()
        # A plausible card-present transaction near the victim's home...
        m1 = self.rng.choice([m for m in self.merchants
                              if m.channel in ("in_store", "both")] or self.merchants)
        lat1, lon1 = jitter_coord(victim.home_lat, victim.home_lon, self.rng, km=6)
        out.append(make_transaction(
            account=victim, merchant=m1, amount=round(self.rng.uniform(10, 120), 2),
            when=t, channel="in_store", entry_mode=self.rng.choice(["chip", "contactless"]),
            lat=lat1, lon=lon1, is_fraud=1, fraud_type="geo_anomaly"))
        # ...then a physical transaction far away only minutes later.
        t2 = t + timedelta(minutes=self.rng.randint(20, 90))
        lat2, lon2 = _fraud_loc(fraudster, self.rng)
        m2 = self.rng.choice([m for m in self.merchants
                              if m.channel in ("in_store", "both")] or self.merchants)
        out.append(make_transaction(
            account=victim, merchant=m2, amount=round(self.rng.uniform(50, 800), 2),
            when=t2, channel="in_store", entry_mode=self.rng.choice(["swipe", "chip"]),
            lat=lat2, lon=lon2, is_fraud=1, fraud_type="geo_anomaly",
            is_international=self._intl(fraudster)))
        return out

    def cnp_high_value(self, victim, fraudster) -> list[Transaction]:
        out = []
        t = self._random_moment()
        lat, lon = _fraud_loc(fraudster, self.rng)
        for _ in range(self.rng.randint(1, 3)):
            m = self.rng.choice(_merchants_in(self.HIGH_VALUE_CATS,
                                              self.merchants, self.rng, "online"))
            amt = round(self.rng.uniform(500, 4000), 2)
            out.append(make_transaction(
                account=victim, merchant=m, amount=amt, when=t,
                channel="online", entry_mode="ecommerce", lat=lat, lon=lon,
                is_fraud=1, fraud_type="cnp_high_value",
                is_international=self._intl(fraudster)))
            t = t + timedelta(hours=self.rng.randint(1, 12))
        return out

    def run_scheme(self, strategy, victim, fraudster) -> list[Transaction]:
        return {
            "card_testing": self.card_testing,
            "stolen_card_spree": self.stolen_card_spree,
            "account_takeover": self.account_takeover,
            "geo_anomaly": self.geo_anomaly,
            "cnp_high_value": self.cnp_high_value,
        }[strategy](victim, fraudster)


def generate_fraud_transactions(cfg: SimConfigProto, rng: random.Random,
                                accounts: list[Account],
                                merchants: list[Merchant],
                                products: list[Product],
                                fraudsters: list[Fraudster]):
    """Return (fraud_transactions, account_change_records)."""
    engine = FraudEngine(cfg, rng, merchants, products)

    n_compromised = max(1, int(len(accounts) * cfg.compromise_rate))
    n_ato = max(1, int(len(accounts) * cfg.ato_rate))
    victims = rng.sample(accounts, k=min(len(accounts), n_compromised))
    ato_victims = rng.sample(accounts, k=min(len(accounts), n_ato))

    fraud_txns: list[Transaction] = []

    # Account-takeover victims (dedicated scheme).
    for victim in ato_victims:
        fraudster = rng.choice(fraudsters)
        fraud_txns += engine.run_scheme("account_takeover", victim, fraudster)

    # Remaining compromised cards: each fraudster applies their preferred
    # strategy, with some spillover into other schemes.
    for victim in victims:
        fraudster = rng.choice(fraudsters)
        strategy = fraudster.strategy
        if strategy == "account_takeover":
            strategy = rng.choice(["card_testing", "stolen_card_spree",
                                   "cnp_high_value", "geo_anomaly"])
        fraud_txns += engine.run_scheme(strategy, victim, fraudster)
        # A compromised card is sometimes hit by a second scheme.
        if rng.random() < 0.25:
            second = rng.choice(["card_testing", "geo_anomaly", "cnp_high_value"])
            fraud_txns += engine.run_scheme(second, victim, rng.choice(fraudsters))

    return fraud_txns, engine.account_changes
