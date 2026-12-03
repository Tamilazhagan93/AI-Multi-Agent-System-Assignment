"""Supervisor tool: cost arithmetic is done HERE, in code — never by the LLM."""
from __future__ import annotations

import config
from core.agent import Tool
from core.events import RunContext
from tools.common import inr
from tools.flight_tools import find_flight
from tools.hotel_tools import find_hotel, rooms_needed, stay_nights


def calculate_trip_cost(args: dict, ctx: RunContext) -> dict:
    travellers = int(args.get("travellers") or 1)
    budget = args.get("budget")
    budget = float(budget) if budget not in (None, "", 0) else None

    lines = []
    for fid in args.get("flight_ids") or []:
        f = find_flight(fid)
        lines.append({
            "item": f"Flight {f['flight_no']} ({f['airline']}) {f['origin']}→{f['destination']} "
                    f"{f['date']} {f['depart']}",
            "unit_price": f["price"], "quantity": f"{travellers} passenger(s)",
            "amount": f["price"] * travellers,
        })
    if args.get("hotel_id"):
        h = find_hotel(args["hotel_id"])
        nights = stay_nights(args["check_in"], args["check_out"])
        rooms = rooms_needed(h, travellers)
        lines.append({
            "item": f"Hotel {h['name']} ({h['area']})",
            "unit_price": h["price_per_night"],
            "quantity": f"{rooms} room(s) × {nights} night(s)",
            "amount": h["price_per_night"] * rooms * nights,
        })

    total = sum(line["amount"] for line in lines)
    within = None if budget is None else total <= budget
    difference = None if budget is None else budget - total

    with ctx.lock:
        retries_left = config.MAX_BUDGET_RETRIES - ctx.state.get("retries_used", 0)
        option = {"flight_ids": args.get("flight_ids") or [], "hotel_id": args.get("hotel_id"),
                  "total": total, "budget": budget,"within_budget": within}
        ctx.state.setdefault("options_checked", []).append(option)
        closest = min(ctx.state["options_checked"], key=lambda o: o["total"])
        ctx.state["last_cost"] = option

    md = ["| Item | Price | Qty | Amount |", "|---|---:|---|---:|"]
    md += [f"| {l['item']} | {inr(l['unit_price'])} | {l['quantity']} | {inr(l['amount'])} |"
           for l in lines]
    md.append(f"| **Total** | | | **{inr(total)}** |")
    if budget is not None:
        md.append(f"| Budget | | | {inr(budget)} |")
        md.append(f"| {'Under budget by' if within else 'Over budget by'} | | | "
                  f"{inr(abs(difference))} |")

    if budget is None:
        next_step = "No budget given. Write the final plan."
    elif within:
        next_step = "Within budget. Write the final plan."
    elif retries_left > 0:
        next_step = (f"Over budget by {inr(-difference)}. You have {retries_left} retry(ies) "
                     "left: ask the specialist with the biggest saving potential for a "
                     "cheaper option, then call calculate_trip_cost again.")
    else:
        next_step = ("Over budget and no retries left. Tell the customer nothing fits the "
                     "budget and present `closest_option` (the cheapest combination checked).")

    return {
        "lines": lines, "total": total, "total_display": inr(total),
        "budget": budget, "within_budget": within,
        "difference": difference,
        "retries_used": config.MAX_BUDGET_RETRIES - retries_left,
        "retries_left": retries_left,
        "closest_option": {**closest, "total_display": inr(closest["total"])},
        "breakdown_markdown": "\n".join(md),
        "next_step": next_step,
    }


BUDGET_TOOLS = [
    Tool(
        name="calculate_trip_cost",
        description="Add up the trip cost in code and compare it with the budget. Pass the "
                    "IDs the specialists selected. Returns a ready-made markdown cost table.",
        parameters={
            "type": "object",
            "properties": {
                "flight_ids": {"type": "array", "items": {"type": "string"},
                               "description": "Selected flight_id values, e.g. ['6E-511@2027-01-15']"},
                "hotel_id": {"type": "string", "description": "Selected hotel_id (omit if no hotel)"},
                "check_in": {"type": "string", "description": "YYYY-MM-DD"},
                "check_out": {"type": "string", "description": "YYYY-MM-DD"},
                "travellers": {"type": "integer"},
                "budget": {"type": "number", "description": "Customer budget in INR (omit if none)"},
            },
            "required": ["flight_ids", "travellers"],
        },
        fn=calculate_trip_cost,
    ),
]
