"""Build the static population: banks, accounts, merchants, products, fraudsters."""

from __future__ import annotations

import random

from faker import Faker

from .config_types import SimConfigProto
from .entities import Account, Bank, Fraudster, Merchant, Product
from .utils import generate_card_number, jitter_coord, mask_pan

# Merchant categories with an associated MCC, typical channel and a price band
# (min, max) that products in that category fall into.
MERCHANT_CATEGORIES = [
    ("Grocery",            "5411", "in_store", (3, 180)),
    ("Restaurant",         "5812", "in_store", (8, 120)),
    ("Fast Food",          "5814", "in_store", (4, 35)),
    ("Gas Station",        "5541", "in_store", (15, 90)),
    ("Department Store",   "5311", "both",     (10, 400)),
    ("Electronics",        "5732", "both",     (20, 2500)),
    ("Clothing",           "5651", "both",     (12, 350)),
    ("Pharmacy",           "5912", "in_store", (4, 150)),
    ("Airline",            "4511", "online",   (80, 1800)),
    ("Hotel",              "7011", "both",      (60, 900)),
    ("Ride Share",         "4121", "online",   (5, 90)),
    ("Streaming Service",  "5815", "online",    (5, 30)),
    ("Online Marketplace", "5942", "online",    (6, 1200)),
    ("Home Improvement",   "5200", "in_store", (8, 800)),
    ("Jewelry",            "5944", "both",      (40, 6000)),
    ("Gaming/Digital",     "5816", "online",    (1, 200)),
]

PRODUCT_NOUNS = {
    "Grocery": ["Milk", "Bread", "Eggs", "Coffee", "Cereal", "Produce Box"],
    "Restaurant": ["Dinner for Two", "Lunch Special", "Family Meal", "Brunch"],
    "Fast Food": ["Combo Meal", "Burger", "Fries", "Shake"],
    "Gas Station": ["Regular Fuel", "Premium Fuel", "Car Wash", "Snacks"],
    "Department Store": ["Bedding Set", "Cookware", "Toy", "Home Decor"],
    "Electronics": ["Headphones", "Laptop", "Smartphone", "Monitor", "Tablet"],
    "Clothing": ["Jeans", "Sneakers", "Jacket", "Dress", "T-Shirt"],
    "Pharmacy": ["Vitamins", "Prescription", "First Aid Kit", "Toiletries"],
    "Airline": ["Economy Ticket", "Business Ticket", "Baggage Fee"],
    "Hotel": ["One Night Stay", "Suite Upgrade", "Weekend Package"],
    "Ride Share": ["City Ride", "Airport Transfer", "Pool Ride"],
    "Streaming Service": ["Monthly Plan", "Annual Plan", "Family Plan"],
    "Online Marketplace": ["Gadget", "Book", "Kitchen Item", "Gift Card"],
    "Home Improvement": ["Power Drill", "Paint", "Lumber", "Light Fixture"],
    "Jewelry": ["Necklace", "Watch", "Ring", "Bracelet"],
    "Gaming/Digital": ["Game Download", "In-Game Credits", "Season Pass"],
}


def build_banks(cfg: SimConfigProto, rng: random.Random) -> list[Bank]:
    names = ["Northgate Bank", "Silverline Financial", "Everpeak Credit Union",
             "Union Harbor Bank", "Meridian Trust", "Crestwood Bank",
             "Pioneer National", "Cascade Federal"]
    banks: list[Bank] = []
    used_bins: set[str] = set()
    for i in range(cfg.n_banks):
        # BINs beginning with 4 (Visa-like) or 5 (Mastercard-like).
        while True:
            bin_prefix = rng.choice("45") + "".join(str(rng.randint(0, 9)) for _ in range(5))
            if bin_prefix not in used_bins:
                used_bins.add(bin_prefix)
                break
        banks.append(Bank(bank_id=f"BANK{i+1:02d}",
                          name=names[i % len(names)],
                          bin_prefix=bin_prefix))
    return banks


def build_merchants(cfg: SimConfigProto, rng: random.Random,
                    faker: Faker) -> list[Merchant]:
    merchants: list[Merchant] = []
    for i in range(cfg.n_merchants):
        cat, mcc, channel, _band = rng.choice(MERCHANT_CATEGORIES)
        city, state, lat, lon = rng.choice(cfg.cities)
        mlat, mlon = jitter_coord(lat, lon, rng, km=12)
        # Online / high-value categories carry more baseline fraud risk.
        base_risk = {
            "Electronics": 0.8, "Jewelry": 0.85, "Online Marketplace": 0.7,
            "Gaming/Digital": 0.75, "Airline": 0.6, "Gift Card": 0.9,
        }.get(cat, 0.25)
        risk = round(min(1.0, base_risk * rng.uniform(0.7, 1.3)), 3)
        suffix = rng.choice(["Store", "Shop", "Co", "Outlet", "Market",
                             "Express", "Direct", "Online", "Plus"])
        name = f"{faker.last_name()} {cat} {suffix}"
        merchants.append(Merchant(
            merchant_id=f"MERCH{i+1:03d}", name=name, category=cat, mcc=mcc,
            city=city, state=state, lat=mlat, lon=mlon,
            channel=channel, risk=risk))
    return merchants


def build_products(cfg: SimConfigProto, rng: random.Random,
                   merchants: list[Merchant]) -> list[Product]:
    band_by_cat = {c[0]: c[3] for c in MERCHANT_CATEGORIES}
    products: list[Product] = []
    for i in range(cfg.n_products):
        merchant = rng.choice(merchants)
        lo, hi = band_by_cat[merchant.category]
        nouns = PRODUCT_NOUNS.get(merchant.category, ["Item"])
        name = f"{rng.choice(nouns)}"
        # Skewed toward the low end of the band (most purchases are cheap).
        price = round(lo + (hi - lo) * (rng.random() ** 2.2), 2)
        products.append(Product(
            product_id=f"PROD{i+1:04d}", name=name, category=merchant.category,
            price=max(1.0, price), merchant_id=merchant.merchant_id))
    return products


def build_accounts(cfg: SimConfigProto, rng: random.Random, faker: Faker,
                   banks: list[Bank], merchants: list[Merchant]) -> list[Account]:
    accounts: list[Account] = []
    categories = [c[0] for c in MERCHANT_CATEGORIES]
    for i in range(cfg.n_accounts):
        bank = rng.choice(banks)
        city, state, lat, lon = rng.choice(cfg.cities)
        hlat, hlon = jitter_coord(lat, lon, rng, km=15)
        pan = generate_card_number(bank.bin_prefix, rng)
        first, last = faker.first_name(), faker.last_name()
        # Behavioural profile.
        daily_rate = max(0.05, rng.gauss(cfg.legit_txn_per_account_per_day, 0.5))
        avg_amount = round(rng.lognormvariate(3.4, 0.6), 2)  # ~ $30 median
        prefs = rng.sample(categories, k=rng.randint(3, 6))
        local_merchants = [m.merchant_id for m in merchants
                           if m.city == city and m.category in prefs]
        expiry_year = rng.randint(27, 31)
        accounts.append(Account(
            account_id=f"ACCT{i+1:05d}", bank_id=bank.bank_id,
            first_name=first, last_name=last,
            email=f"{first.lower()}.{last.lower()}{rng.randint(1,999)}@{faker.free_email_domain()}",
            phone=faker.phone_number(),
            street=faker.street_address(), city=city, state=state,
            zip_code=faker.postcode(),
            home_lat=hlat, home_lon=hlon,
            pan=pan, card_masked=mask_pan(pan),
            card_expiry=f"{rng.randint(1,12):02d}/{expiry_year}",
            credit_limit=float(rng.choice([1000, 2500, 5000, 7500, 10000, 15000, 25000])),
            daily_rate=daily_rate, avg_amount=avg_amount,
            preferred_categories=prefs, home_merchants=local_merchants,
            online_affinity=round(min(0.9, max(0.05, rng.gauss(0.35, 0.15))), 3),
        ))
    return accounts


def build_fraudsters(cfg: SimConfigProto, rng: random.Random,
                     faker: Faker) -> list[Fraudster]:
    strategies = ["card_testing", "stolen_card_spree", "account_takeover",
                  "geo_anomaly", "cnp_high_value"]
    fraudsters: list[Fraudster] = []
    for i in range(cfg.n_fraudsters):
        # Most fraudsters operate abroad; some are domestic.
        if rng.random() < 0.65:
            city, state, lat, lon = rng.choice(cfg.foreign_cities)
        else:
            city, state, lat, lon = rng.choice(cfg.cities)
        flat, flon = jitter_coord(lat, lon, rng, km=20)
        fraudsters.append(Fraudster(
            fraudster_id=f"FRAUD{i+1:03d}",
            handle=faker.user_name(),
            city=city, state=state, lat=flat, lon=flon,
            strategy=rng.choice(strategies)))
    return fraudsters
