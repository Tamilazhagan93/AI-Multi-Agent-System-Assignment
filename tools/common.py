"""Helpers shared by the tools: data loading, date parsing, city codes."""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from functools import lru_cache

import config

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

# Departure-time windows used for the "time preference"
TIME_WINDOWS = {
    "morning": (5, 12),
    "afternoon": (12, 17),
    "evening": (17, 21),
    "night": (21, 29),   # 21:00 – 05:00 (next day)
}


@lru_cache
def flights_data() -> dict:
    return json.loads((config.DATA_DIR / "flights.json").read_text(encoding="utf-8"))


@lru_cache
def hotels_data() -> dict:
    return json.loads((config.DATA_DIR / "hotels.json").read_text(encoding="utf-8"))


def parse_date(value: str, today: date | None = None) -> date:
    """Accepts '2027-01-15', '15 Jan', '15 January 2027', 'Jan 15'.
    A date without a year means its next occurrence from today."""
    value = (value or "").strip()
    today = today or date.today()
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        pass
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})\.?\s*(\d{4})?", value) or \
        re.search(r"([A-Za-z]{3,9})\.?\s*(\d{1,2})(?:,?\s*(\d{4}))?", value)
    if not m:
        raise ValueError(f"Could not read date '{value}'. Use YYYY-MM-DD.")
    a, b, year = m.groups()
    day, month_txt = (a, b) if a.isdigit() else (b, a)
    month = MONTHS.get(month_txt[:3].lower())
    if not month:
        raise ValueError(f"Unknown month in '{value}'.")
    if year:
        return date(int(year), month, int(day))
    d = date(today.year, month, int(day))
    return d if d >= today else date(today.year + 1, month, int(day))


def airport_code(city: str) -> str:
    key = (city or "").strip().lower()
    codes = flights_data()["airports"]
    if key in codes:
        return codes[key]
    for name, code in codes.items():           # "Chennai (MAA)", "Goa airport" …
        if name in key:
            return code
    raise ValueError(f"No airport found for '{city}'. Known: "
                     f"{sorted(set(codes.values()))}")


def hour_of(hhmm: str) -> int:
    return int(hhmm.split(":")[0])


def in_window(hhmm: str, preference: str) -> bool:
    pref = (preference or "any").strip().lower()
    if pref not in TIME_WINDOWS:
        return True
    start, end = TIME_WINDOWS[pref]
    h = hour_of(hhmm)
    h = h + 24 if h < 5 and end > 24 else h
    return start <= h < end


def inr(amount: int | float) -> str:
    """Indian digit grouping: 123456 -> ₹1,23,456"""
    n = int(round(amount))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
        s = f"{head},{tail}"
    return f"{sign}₹{s}"
