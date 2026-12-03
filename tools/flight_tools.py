"""Flight Agent tools (only the Flight Agent gets these)."""
from __future__ import annotations

from core.agent import Tool
from tools.common import airport_code, flights_data, in_window, parse_date


def find_flight(flight_id: str) -> dict:
    """flight_id looks like '6E-511@2027-01-15'."""
    flight_no, _, day = flight_id.partition("@")
    for s in flights_data()["schedules"]:
        if s["flight_no"] == flight_no:
            return {**s, "date": day, "flight_id": flight_id}
    raise ValueError(f"Unknown flight id '{flight_id}'")


def search_flights(args: dict, ctx=None) -> dict:
    origin = airport_code(args["origin"])
    destination = airport_code(args["destination"])
    day = parse_date(args["date"]).isoformat()
    pref = (args.get("time_preference") or "any").lower()
    passengers = int(args.get("passengers") or 1)

    matches = []
    for s in flights_data()["schedules"]:
        if s["origin"] == origin and s["destination"] == destination \
                and in_window(s["depart"], pref):
            matches.append({
                "flight_id": f"{s['flight_no']}@{day}",
                "airline": s["airline"], "flight_no": s["flight_no"],
                "date": day, "depart": s["depart"], "arrive": s["arrive"],
                "stops": s["stops"],
                "price_per_person": s["price"],
                "total_for_passengers": s["price"] * passengers,   # arithmetic in code
            })
    matches.sort(key=lambda f: f["price_per_person"])        # cheapest first
    return {"origin": origin, "destination": destination, "date": day,
            "time_preference": pref, "passengers": passengers,
            "count": len(matches), "options": matches,
            "note": "Sorted cheapest first." if matches else
                    "No flights in that time window. Try time_preference='any'."}


FLIGHT_TOOLS = [
    Tool(
        name="search_flights",
        description="Search one-way flights for ONE leg on ONE date. Returns options "
                    "sorted cheapest first. Call once per leg (outbound, return).",
        parameters={
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "City or airport code, e.g. Chennai"},
                "destination": {"type": "string", "description": "City or airport code, e.g. Goa"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time_preference": {"type": "string",
                                    "enum": ["morning", "afternoon", "evening", "night", "any"]},
                "passengers": {"type": "integer"},
            },
            "required": ["origin", "destination", "date"],
        },
        fn=search_flights,
    ),
]
