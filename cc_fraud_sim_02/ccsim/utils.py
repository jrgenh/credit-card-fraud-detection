"""Low-level helpers: geography, timing and card-number arithmetic."""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def jitter_coord(lat: float, lon: float, rng: random.Random, km: float = 8.0):
    """Return a coordinate randomly offset from (lat, lon) by up to ~km.

    Used so that repeated visits to "the same city" do not all land on the
    exact same point, while staying local.
    """
    # ~111 km per degree of latitude; longitude scaled by cos(latitude).
    dlat = rng.uniform(-km, km) / 111.0
    dlon = rng.uniform(-km, km) / (111.0 * max(0.1, math.cos(math.radians(lat))))
    return round(lat + dlat, 6), round(lon + dlon, 6)


# --- Luhn / card numbers -----------------------------------------------------

def _luhn_check_digit(number_without_check: str) -> str:
    """Compute the Luhn check digit for a numeric string."""
    digits = [int(d) for d in number_without_check]
    # The check digit is appended, so positions alternate starting from the
    # right of the *full* number; double every second digit from the right.
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:  # will be the second-from-right once check digit added
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - (total % 10)) % 10)


def luhn_is_valid(pan: str) -> bool:
    digits = [int(d) for d in pan]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def generate_card_number(bin_prefix: str, rng: random.Random, length: int = 16) -> str:
    """Generate a Luhn-valid PAN beginning with ``bin_prefix``."""
    body_len = length - len(bin_prefix) - 1  # minus the check digit
    body = "".join(str(rng.randint(0, 9)) for _ in range(body_len))
    partial = bin_prefix + body
    return partial + _luhn_check_digit(partial)


def mask_pan(pan: str) -> str:
    """Mask a PAN for logging: keep first 6 (BIN) and last 4."""
    if len(pan) <= 10:
        return pan
    return pan[:6] + ("*" * (len(pan) - 10)) + pan[-4:]


# --- timing ------------------------------------------------------------------

def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def random_time_of_day(day: datetime, rng: random.Random,
                       night: bool = False) -> datetime:
    """Return a datetime on ``day`` with a realistic time-of-day.

    Legitimate activity is concentrated during waking hours; ``night=True``
    biases toward the small hours (a weak fraud signal).
    """
    if night:
        hour = rng.choice([0, 1, 2, 3, 3, 4, 23])
    else:
        # Peaks around midday and early evening.
        hour = int(min(23, max(6, rng.gauss(14, 4))))
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    return day.replace(hour=hour, minute=minute, second=second, microsecond=0)
