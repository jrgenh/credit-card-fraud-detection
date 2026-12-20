"""Dataclasses describing the actors and objects in the simulated economy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Bank:
    bank_id: str
    name: str
    bin_prefix: str          # 6-digit issuer identification number
    country: str = "US"


@dataclass
class Account:
    account_id: str
    bank_id: str
    # --- owner PII -----------------------------------------------------------
    first_name: str
    last_name: str
    email: str
    phone: str
    street: str
    city: str
    state: str
    zip_code: str
    home_lat: float
    home_lon: float
    # --- card ----------------------------------------------------------------
    pan: str                 # full synthetic primary account number
    card_masked: str
    card_expiry: str         # MM/YY
    credit_limit: float
    # --- behavioural profile (drives legitimate spending) --------------------
    daily_rate: float                    # expected legit txns per day
    avg_amount: float                    # log-normal centre of spend
    preferred_categories: list = field(default_factory=list)
    home_merchants: list = field(default_factory=list)  # merchant_ids favoured
    online_affinity: float = 0.35        # P(a given txn is card-not-present)

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


@dataclass
class Merchant:
    merchant_id: str
    name: str
    category: str            # human-readable category
    mcc: str                 # merchant category code
    city: str
    state: str
    lat: float
    lon: float
    channel: str             # 'in_store', 'online', or 'both'
    risk: float              # baseline compromise/fraud attractiveness [0,1]


@dataclass
class Product:
    product_id: str
    name: str
    category: str
    price: float
    merchant_id: str


@dataclass
class Fraudster:
    fraudster_id: str
    handle: str
    # Operating base (often foreign for card-not-present schemes).
    city: str
    state: str
    lat: float
    lon: float
    # Preferred scheme; see ccsim.fraud for the catalogue.
    strategy: str


@dataclass
class Transaction:
    transaction_id: str
    timestamp: str
    account_id: str
    card_masked: str
    bank_id: str
    merchant_id: str
    merchant_name: str
    merchant_category: str
    mcc: str
    product_id: Optional[str]
    amount: float
    currency: str
    channel: str             # 'in_store' | 'online'
    entry_mode: str          # 'chip' | 'contactless' | 'swipe' | 'ecommerce'
    lat: float
    lon: float
    distance_from_home_km: float
    is_international: int
    is_fraud: int
    fraud_type: str          # '' for legitimate transactions
    # Chargebacks are assigned in a post-processing pass and are only loosely
    # coupled to is_fraud: some fraud is never disputed, and some legitimate
    # charges are (friendly fraud, merchant errors, undelivered goods, ...).
    is_chargeback: int = 0
    chargeback_reason: str = ""   # '' when no chargeback was filed

    def as_row(self) -> dict:
        return {
            "transaction_id": self.transaction_id,
            "timestamp": self.timestamp,
            "account_id": self.account_id,
            "card_masked": self.card_masked,
            "bank_id": self.bank_id,
            "merchant_id": self.merchant_id,
            "merchant_name": self.merchant_name,
            "merchant_category": self.merchant_category,
            "mcc": self.mcc,
            "product_id": self.product_id or "",
            "amount": f"{self.amount:.2f}",
            "currency": self.currency,
            "channel": self.channel,
            "entry_mode": self.entry_mode,
            "lat": f"{self.lat:.6f}",
            "lon": f"{self.lon:.6f}",
            "distance_from_home_km": f"{self.distance_from_home_km:.1f}",
            "is_international": self.is_international,
            "is_fraud": self.is_fraud,
            "fraud_type": self.fraud_type,
            "is_chargeback": self.is_chargeback,
            "chargeback_reason": self.chargeback_reason,
        }


TRANSACTION_FIELDS = [
    "transaction_id", "timestamp", "account_id", "card_masked", "bank_id",
    "merchant_id", "merchant_name", "merchant_category", "mcc", "product_id",
    "amount", "currency", "channel", "entry_mode", "lat", "lon",
    "distance_from_home_km", "is_international", "is_fraud", "fraud_type",
    "is_chargeback", "chargeback_reason",
]
