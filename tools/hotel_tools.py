"""Hotel Agent tools (only the Hotel Agent gets these)."""
from __future__ import annotations

import math
from datetime import timedelta

from core.agent import Tool
from tools.common import hotels_data, parse_date


def find_hotel(hotel_id: str) -> dict:
    for h in hotels_data()["hotels"]:
        if h["hotel_id"] == hotel_id:
            return h
    raise ValueError(f"Unknown hotel id '{hotel_id}'")


def rooms_needed(hotel: dict, guests: int) -> int:
    return max(1, math.ceil(guests / hotel["max_guests_per_room"]))


def stay_nights(check_in: str, check_out: str) -> int:
    nights = (parse_date(check_out) - parse_date(check_in)).days
    if nights <= 0:
        raise ValueError("check_out must be after check_in")
    return nights


def search_hotels(args: dict, ctx=None) -> dict:
    location = (args.get("location") or "").lower()
    ci, co = parse_date(args["check_in"]), parse_date(args["check_out"])
    nights = stay_nights(ci.isoformat(), co.isoformat())
    guests = int(args.get("guests") or 1)
    sort_by = (args.get("sort_by") or "rating").lower()
    stay_dates = {(ci + timedelta(days=i)).isoformat() for i in range(nights)}

    hotels = hotels_data()["hotels"]
    in_area = [h for h in hotels if h["area"].lower() in location]
    in_city = [h for h in hotels if h["city"].lower() in location]
    pool, match_level = (in_area, "area") if in_area else (in_city or hotels, "city")

    options, sold_out = [], []
    for h in pool:
        if stay_dates & set(h["sold_out_dates"]):
            sold_out.append(h["name"])
            continue
        rooms = rooms_needed(h, guests)
        options.append({
            "hotel_id": h["hotel_id"], "name": h["name"], "area": h["area"],
            "rating": h["rating"], "amenities": h["amenities"],
            "price_per_room_night": h["price_per_night"], "rooms": rooms,
            "nights": nights,
            "total_stay_cost": h["price_per_night"] * rooms * nights,   # code arithmetic
        })
    key = (lambda o: o["total_stay_cost"]) if sort_by == "price" \
        else (lambda o: (-o["rating"], o["total_stay_cost"]))
    options.sort(key=key)
    return {"location": args.get("location"), "matched_on": match_level,
            "check_in": ci.isoformat(), "check_out": co.isoformat(),
            "nights": nights, "guests": guests, "sorted_by": sort_by,
            "sold_out_for_dates": sold_out, "options": options}


HOTEL_TOOLS = [
    Tool(
        name="search_hotels",
        description="Search hotels by location (area or city), dates and guest count. "
                    "Skips hotels sold out on any night. Rooms and total stay cost are "
                    "calculated for you.",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "e.g. 'Calangute Beach, Goa'"},
                "check_in": {"type": "string", "description": "YYYY-MM-DD"},
                "check_out": {"type": "string", "description": "YYYY-MM-DD"},
                "guests": {"type": "integer"},
                "sort_by": {"type": "string", "enum": ["rating", "price"],
                            "description": "'price' when asked for the cheapest option"},
            },
            "required": ["location", "check_in", "check_out", "guests"],
        },
        fn=search_hotels,
    ),
]
