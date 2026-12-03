"""
Offline stand-in for Gemini (LLM_PROVIDER=mock).

It follows the same instructions with simple rules, so you can demo the UI and run the
tests without an API key. It returns the same shape as the real model, including several
tool calls in one reply (parallel delegation). It does NOT do cost arithmetic: totals
always come from calculate_trip_cost.
"""
from __future__ import annotations

import json
import re
import time

import config
from core.llm import LLM, LLMReply, ToolCall
from tools.common import parse_date

SELECTION_RE = re.compile(r"SELECTION_JSON:\s*(\{.*\})")


def _results(messages: list[dict]) -> list[dict]:
    return [r for m in messages if m["role"] == "tool" for r in m["results"]]


def _kv(text: str) -> dict:
    """Parse 'key: value; key: value' task text written by the mock supervisor."""
    out = {}
    for part in re.split(r"[;\n]", text):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower().split(".")[-1].strip()] = v.strip().rstrip(".")
    return out


def _selection(text: str) -> dict:
    m = SELECTION_RE.search(text or "")
    return json.loads(m.group(1)) if m else {}


def _strip_selection(text: str) -> str:
    return SELECTION_RE.sub("", text or "").strip()


def parse_request(text: str) -> dict:
    """What the real LLM 'understands' from the request — done with regexes here."""
    t = " ".join(text.split())
    low = t.lower()
    p: dict = {}
    m = re.search(r"from\s+([A-Za-z ]+?)\s+to\s+([A-Za-z]+)", t)
    if m:
        p["origin"], p["destination"] = m.group(1).strip(), m.group(2)
    else:
        m = re.search(r"\bto\s+([A-Z][A-Za-z]+)", t)
        p["origin"], p["destination"] = config.HOME_CITY, (m.group(1) if m else "Goa")
        p["origin_assumed"] = True
    d = r"\d{1,2}\s*[A-Za-z]{3,9}"
    m = re.search(rf"({d})\s*(?:to|-|–|until|till)\s*({d})", t)
    if m:
        p["depart"], p["return"] = (parse_date(m.group(1)).isoformat(),
                                    parse_date(m.group(2)).isoformat())
    else:
        m = re.search(r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s*([A-Za-z]{3,9})", t)
        if m:
            p["depart"] = parse_date(f"{m.group(1)} {m.group(3)}").isoformat()
            p["return"] = parse_date(f"{m.group(2)} {m.group(3)}").isoformat()
        else:
            m = re.search(rf"({d})", t)
            p["depart"] = parse_date(m.group(1)).isoformat() if m else None
    m = re.search(r"(\d+)\s*(?:adults?|people|persons|travell?ers|guests|pax)", low)
    p["travellers"] = int(m.group(1)) if m else 1
    p["time_preference"] = next((w for w in ("morning", "afternoon", "evening", "night")
                                 if w in low), "any")
    m = re.search(r"(?:hotel|stay)\s+(?:near|in|at|close to)\s+([^.,;]+)", t, re.I)
    p["hotel_location"] = m.group(1).strip() if m else p["destination"]
    m = re.search(r"(?:budget|under|within)[^\d₹]*₹?\s*([\d,]+)", t, re.I) or \
        re.search(r"₹\s*([\d,]+)", t)
    p["budget"] = int(m.group(1).replace(",", "")) if m else None
    p["wants_hotel"] = any(w in low for w in ("hotel", "stay", "trip", "holiday", "vacation"))
    p["wants_flight"] = "hotel only" not in low
    return p


class MockLLM(LLM):
    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def generate(self, agent_name, system, messages, tools):
        if self.delay:
            time.sleep(self.delay)
        if agent_name == "Flight Agent":
            return self._flight(messages)
        if agent_name == "Hotel Agent":
            return self._hotel(messages)
        return self._supervisor(messages)

    # ------------------------------------------------------------ specialists
    def _flight(self, messages):
        task = _kv(messages[0]["text"])
        results = _results(messages)
        if not results:
            pref = task.get("time preference", "any")
            base = {"origin": task["origin"], "destination": task["destination"],
                    "passengers": int(task.get("passengers", 1)), "time_preference": pref}
            calls = [ToolCall("search_flights", {**base, "date": task["depart"]})]
            if task.get("return") and task["return"].lower() != "none":
                calls.append(ToolCall("search_flights", {
                    **base, "origin": task["destination"], "destination": task["origin"],
                    "date": task["return"]}))
            return LLMReply(text="Searching both legs at once." if len(calls) > 1 else "",
                            tool_calls=calls)
        ids, lines = [], []
        for r in results:
            res = r["result"]
            opts = res.get("options", [])
            if not opts:
                lines.append(f"- {res.get('origin')}→{res.get('destination')} "
                             f"{res.get('date')}: no flight found.")
                continue
            f = opts[0]
            ids.append(f["flight_id"])
            lines.append(f"- {res['origin']}→{res['destination']} {f['date']}: "
                         f"{f['airline']} {f['flight_no']}, {f['depart']}–{f['arrive']}, "
                         f"₹{f['price_per_person']:,}/person (₹{f['total_for_passengers']:,} "
                         f"for {res['passengers']}) — cheapest {res['time_preference']} option.")
        text = "Cheapest matching flights:\n" + "\n".join(lines) + \
               "\nSELECTION_JSON: " + json.dumps({"flight_ids": ids})
        return LLMReply(text=text)

    def _hotel(self, messages):
        task = _kv(messages[0]["text"])
        results = _results(messages)
        cheaper = "cheap" in messages[0]["text"].lower()
        if not results:
            return LLMReply(tool_calls=[ToolCall("search_hotels", {
                "location": task["location"], "check_in": task["check in"],
                "check_out": task["check out"], "guests": int(task.get("guests", 1)),
                "sort_by": "price" if cheaper else "rating"})])
        res = results[-1]["result"]
        opts = res.get("options", [])
        if not opts:
            return LLMReply(text="No hotel available.\nSELECTION_JSON: "
                                 + json.dumps({"hotel_id": None}))
        h = opts[0]
        alts = ", ".join(f"{o['name']} (₹{o['total_stay_cost']:,})" for o in opts[1:3])
        text = (f"{'Cheapest' if cheaper else 'Best-rated'} hotel: {h['name']}, {h['area']} "
                f"({h['rating']}★) — {h['rooms']} room × {h['nights']} nights at "
                f"₹{h['price_per_room_night']:,}/night = ₹{h['total_stay_cost']:,}."
                + (f"\nAlternatives: {alts}." if alts else "")
                + (f"\nSold out for these dates: {', '.join(res['sold_out_for_dates'])}."
                   if res.get("sold_out_for_dates") else "")
                + "\nSELECTION_JSON: " + json.dumps({"hotel_id": h["hotel_id"]}))
        return LLMReply(text=text)

    # ------------------------------------------------------------- supervisor
    def _flight_task(self, p, cheaper=False):
        pref = "any" if cheaper else p["time_preference"]
        task = (f"Find the cheapest flights. origin: {p['origin']}; destination: "
                f"{p['destination']}; depart: {p['depart']}; return: {p.get('return') or 'none'}; "
                f"passengers: {p['travellers']}; time preference: {pref}")
        if cheaper:
            task += "; note: over budget, find the cheapest flights at any time of day"
        return ToolCall("flight_agent", {"task": task})

    def _hotel_task(self, p, cheaper=False):
        task = (f"Find a hotel. location: {p['hotel_location']}, {p['destination']}; "
                f"check in: {p['depart']}; check out: {p.get('return') or p['depart']}; "
                f"guests: {p['travellers']}")
        if cheaper:
            task += "; note: over budget, find the cheapest option in this area"
        return ToolCall("hotel_agent", {"task": task})

    def _supervisor(self, messages):
        p = parse_request(messages[0]["text"])
        results = _results(messages)
        if not results:
            calls = [self._flight_task(p)]
            if p["wants_hotel"] and p.get("return"):
                calls.append(self._hotel_task(p))
            return LLMReply(text="Delegating to "
                            + " and ".join(c.name for c in calls) + ".", tool_calls=calls)

        # latest answer from each specialist
        latest = {}
        for r in results:
            if r["name"] in ("flight_agent", "hotel_agent") and isinstance(r["result"], str):
                latest[r["name"]] = r["result"]
        calls_made = {n: sum(1 for r in results if r["name"] == n)
                      for n in ("flight_agent", "hotel_agent")}
        last_batch = messages[-1]["results"]
        last_names = {r["name"] for r in last_batch}
        costs = [r["result"] for r in results if r["name"] == "calculate_trip_cost"]
        limit_hit = any(isinstance(r["result"], dict) and "Retry limit" in
                        str(r["result"].get("error", "")) for r in last_batch)

        if last_names & {"flight_agent", "hotel_agent"} and not limit_hit:
            sel_f = _selection(latest.get("flight_agent", "")).get("flight_ids", [])
            sel_h = _selection(latest.get("hotel_agent", "")).get("hotel_id")
            args = {"flight_ids": sel_f, "travellers": p["travellers"]}
            if sel_h:
                args.update(hotel_id=sel_h, check_in=p["depart"], check_out=p["return"])
            if p["budget"]:
                args["budget"] = p["budget"]
            return LLMReply(tool_calls=[ToolCall("calculate_trip_cost", args)])

        cost = costs[-1] if costs else None
        if cost and cost.get("within_budget") is False and cost.get("retries_left", 0) > 0 \
                and not limit_hit:
            if p["wants_hotel"] and "hotel_agent" in latest and calls_made["hotel_agent"] < 2:
                return LLMReply(text="Over budget — asking the Hotel Agent for a cheaper stay.",
                                tool_calls=[self._hotel_task(p, cheaper=True)])
            if calls_made["flight_agent"] < 2:
                return LLMReply(text="Still over budget — asking the Flight Agent for cheaper "
                                     "flights at any time of day.",
                                tool_calls=[self._flight_task(p, cheaper=True)])
        return LLMReply(text=self._final(p, latest, cost))

    def _final(self, p, latest, cost):
        out = ["## Your trip plan"]
        if p.get("origin_assumed"):
            out.append(f"_No departure city was given, so I used your home city "
                       f"**{p['origin']}**._")
        out.append("### Flights\n" + _strip_selection(latest.get("flight_agent", "—")))
        if "hotel_agent" in latest:
            out.append("### Hotel\n" + _strip_selection(latest["hotel_agent"]))
        if cost:
            out.append("### Cost breakdown\n" + cost["breakdown_markdown"])
            if cost.get("budget") is None:
                out.append(f"### Budget check\nNo budget given. Total: **{cost['total_display']}**.")
            elif cost["within_budget"]:
                out.append(f"### Budget check\n✅ Total **{cost['total_display']}** fits your "
                           f"budget of ₹{int(cost['budget']):,}.")
            else:
                c = cost["closest_option"]
                out.append(
                    f"### Budget check\n❌ Nothing fits your budget of ₹{int(cost['budget']):,}. "
                    f"I asked the specialists for cheaper options {cost['retries_used']} time(s). "
                    f"The closest plan I found costs **{c['total_display']}** "
                    f"(flights {', '.join(c['flight_ids'])}"
                    + (f", hotel {c['hotel_id']}" if c.get('hotel_id') else "") + "). "
                    "A higher budget, fewer nights or different dates would help.")
        out.append("I can't book directly — reply **confirm** and I'll hand this plan "
                   "over for booking.")
        return "\n\n".join(out)
