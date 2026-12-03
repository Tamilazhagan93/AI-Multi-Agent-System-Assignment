"""
The three agents, built with the same Agent class and agentAsTool().

    Supervisor ──(flight_agent, hotel_agent, calculate_trip_cost)
       ├── Flight Agent ──(search_flights)
       └── Hotel Agent  ──(search_hotels)
"""
from __future__ import annotations

from datetime import date
from typing import Callable

import config
from core.agent import Agent, Tool
from core.events import RunContext
from core.llm import LLM, make_llm
from tools.budget_tools import BUDGET_TOOLS
from tools.flight_tools import FLIGHT_TOOLS
from tools.hotel_tools import HOTEL_TOOLS

FLIGHT_INSTRUCTIONS = """You are the Flight Agent in a travel-planning team.
Your only tool is search_flights. Never invent flights, prices or IDs.

How to work:
- For a round trip, call search_flights for the outbound AND the return leg in the SAME step.
- Pick the CHEAPEST option that matches the date and the time preference.
- If the task allows any time of day (or asks for the cheapest at any time), use time_preference="any".
- If a leg has no flight in the preferred window, say so and use the cheapest at any time.

Reply with a short summary per leg: airline, flight number, date, departure/arrival time,
price per person and total for the passengers (copy the numbers from the tool result).
End with exactly one line (valid JSON, no code fence):
SELECTION_JSON: {"flight_ids": ["<outbound flight_id>", "<return flight_id if any>"]}
If nothing was found use: SELECTION_JSON: {"flight_ids": []}"""

HOTEL_INSTRUCTIONS = """You are the Hotel Agent in a travel-planning team.
Your only tool is search_hotels. Never invent hotels, prices or IDs.

How to work:
- Search with the location, check-in/check-out dates and number of guests you were given.
- Normally recommend the best-rated available hotel in the requested area (sort_by="rating").
- If the task asks for a cheaper/cheapest option, search with sort_by="price" and pick the
  cheapest hotel in the requested area.

Reply with a short summary: hotel name, area, rating, rooms × nights, price per room-night and
total stay cost (copy the numbers from the tool result). Mention up to 2 alternatives.
End with exactly one line (valid JSON, no code fence):
SELECTION_JSON: {"hotel_id": "<hotel_id>"}
If nothing was found use: SELECTION_JSON: {"hotel_id": null}"""

SUPERVISOR_INSTRUCTIONS = """You are the Supervisor of a travel-planning team. Today is {today}.
You do not search yourself. Your tools:
- flight_agent: finds the cheapest flights for given dates and time preference.
- hotel_agent: finds hotels for a location, dates and guest count.
- calculate_trip_cost: adds up the cost IN CODE and compares it with the budget.

Steps:
1. Read the request. Work out: origin (if missing use the customer's home city "{home_city}"
   and say so), destination, dates as YYYY-MM-DD (a date without a year is its next
   occurrence after today), number of travellers (default 1), time preference, hotel
   location, budget.
2. Delegate only what was asked: a flight-only request goes ONLY to flight_agent; a stay-only
   request ONLY to hotel_agent; a trip needs both.
3. When both are needed, call flight_agent AND hotel_agent in the SAME response (parallel
   function calls) so they work at the same time. Give each a complete, self-contained task.
4. Read the SELECTION_JSON line of each specialist and call calculate_trip_cost with those
   IDs, the dates, travellers and budget. Never add up or compare numbers yourself.
5. If the result is over budget and retries_left > 0, ask ONE specialist again for a cheaper
   option (usually the hotel first; for flights you may allow any time of day — tell the
   customer you relaxed the preference). Then call calculate_trip_cost again.
   There are at most {max_retries} retries in total; the tool tells you how many are left.
6. Final reply in markdown:
   ## Your trip plan
   ### Flights  (one line per leg)
   ### Hotel     (if any)
   ### Cost breakdown  (paste breakdown_markdown EXACTLY as returned)
   ### Budget check  (total vs budget, in the tool's numbers)
   If nothing fits the budget, say so clearly, present closest_option as the closest plan,
   and suggest what would help (e.g. a higher budget or other dates). Do not invent numbers.
   You plan trips; you do not book. End by inviting the customer to confirm."""


def build_flight_agent(llm: LLM) -> Agent:
    return Agent(name="Flight Agent", instructions=FLIGHT_INSTRUCTIONS, llm=llm,
                 tools=FLIGHT_TOOLS, max_steps=config.SPECIALIST_MAX_STEPS)


def build_hotel_agent(llm: LLM) -> Agent:
    return Agent(name="Hotel Agent", instructions=HOTEL_INSTRUCTIONS, llm=llm,
                 tools=HOTEL_TOOLS, max_steps=config.SPECIALIST_MAX_STEPS)


def with_retry_limit(tool: Tool) -> Tool:
    """The first call to a specialist is free; every later call is a budget retry.
    Retries are capped at MAX_BUDGET_RETRIES in code (not left to the LLM)."""
    inner = tool.fn

    def guarded(args: dict, ctx: RunContext):
        with ctx.lock:
            calls = ctx.state.setdefault("delegations", {})
            if calls.get(tool.name, 0) >= 1:
                used = ctx.state.get("retries_used", 0)
                if used >= config.MAX_BUDGET_RETRIES:
                    return {"error": f"Retry limit reached ({config.MAX_BUDGET_RETRIES}). "
                                     "Do not delegate again; write the final plan with "
                                     "closest_option."}
                ctx.state["retries_used"] = used + 1
                ctx.emit("Supervisor", "retry", tool=tool.name, retry=used + 1,
                         max_retries=config.MAX_BUDGET_RETRIES)
            calls[tool.name] = calls.get(tool.name, 0) + 1
        return inner(args, ctx)

    return Tool(tool.name, tool.description, tool.parameters, guarded)


def build_supervisor(llm: LLM) -> Agent:
    flight_tool = build_flight_agent(llm).agentAsTool(
        "flight_agent",
        "Flight specialist. Give origin, destination, dates (YYYY-MM-DD), passengers, "
        "time preference, and whether a cheaper / any-time option is needed.")
    hotel_tool = build_hotel_agent(llm).agentAsTool(
        "hotel_agent",
        "Hotel specialist. Give location, check-in, check-out (YYYY-MM-DD), number of "
        "guests, and whether a cheaper option is needed.")
    instructions = SUPERVISOR_INSTRUCTIONS.format(
        today=date.today().isoformat(), home_city=config.HOME_CITY,
        max_retries=config.MAX_BUDGET_RETRIES)
    return Agent(name="Supervisor", instructions=instructions, llm=llm,
                 tools=[with_retry_limit(flight_tool), with_retry_limit(hotel_tool),
                        *BUDGET_TOOLS],
                 max_steps=config.SUPERVISOR_MAX_STEPS)


def plan_trip(request: str, listeners: list[Callable[[dict], None]] | None = None,
              llm: LLM | None = None) -> tuple[str, RunContext]:
    """Entry point used by the CLI, the web server and the tests."""
    ctx = RunContext(listeners=list(listeners or []))
    supervisor = build_supervisor(llm or make_llm())
    try:
        answer = supervisor.run(request, ctx)
    except Exception as exc:
        answer = f"Sorry, planning failed: {type(exc).__name__}: {exc}"
        ctx.emit("Supervisor", "error", text=answer)
    ctx.emit("system", "done", answer=answer, state=_public_state(ctx))
    return answer, ctx


def _public_state(ctx: RunContext) -> dict:
    s = ctx.state
    return {"delegations": s.get("delegations", {}),
            "retries_used": s.get("retries_used", 0),
            "options_checked": s.get("options_checked", []),
            "last_cost": s.get("last_cost")}
