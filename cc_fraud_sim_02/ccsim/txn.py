"""Factory that assembles a Transaction from an account/merchant context."""

from __future__ import annotations

from datetime import datetime

from .entities import Account, Merchant, Transaction
from .utils import haversine_km


def make_transaction(*, account: Account, merchant: Merchant,
                     amount: float, when: datetime, channel: str,
                     entry_mode: str, lat: float, lon: float,
                     product_id: str | None = None,
                     is_fraud: int = 0, fraud_type: str = "",
                     currency: str = "USD",
                     is_international: int = 0) -> Transaction:
    dist = haversine_km(account.home_lat, account.home_lon, lat, lon)
    return Transaction(
        transaction_id="",                      # assigned after global sort
        timestamp=when.strftime("%Y-%m-%d %H:%M:%S"),
        account_id=account.account_id,
        card_masked=account.card_masked,
        bank_id=account.bank_id,
        merchant_id=merchant.merchant_id,
        merchant_name=merchant.name,
        merchant_category=merchant.category,
        mcc=merchant.mcc,
        product_id=product_id,
        amount=round(max(0.01, amount), 2),
        currency=currency,
        channel=channel,
        entry_mode=entry_mode,
        lat=lat,
        lon=lon,
        distance_from_home_km=dist,
        is_international=is_international,
        is_fraud=is_fraud,
        fraud_type=fraud_type,
    )
