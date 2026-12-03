"""
Streamlit UI for the Multi-Agent Travel Planner.

    streamlit run app.py

How the live view works
-----------------------
Streamlit widgets can only be drawn from the main script thread, so:
  1. plan_trip() runs in a background thread and pushes every agent step into a queue
     (QueueListener — the same event stream the CLI and server.py use).
  2. The main thread reads the queue and redraws three placeholders:
     Supervisor (full width) + Flight Agent | Hotel Agent (side by side) + Final plan.
  3. When the run ends, events are kept in st.session_state so the page survives reruns.
"""
from __future__ import annotations

import queue
import re
import threading

import streamlit as st

import config
from agents.travel_agents import plan_trip
from core.events import QueueListener
from samples import SAMPLE_REQUESTS
from tools.common import inr

st.set_page_config(page_title="Multi-Agent Travel Planner", page_icon="✈️", layout="wide")

AGENTS = {
    "Supervisor": ("🟣", "flight_agent · hotel_agent · calculate_trip_cost",
                   config.SUPERVISOR_MAX_STEPS),
    "Flight Agent": ("🔵", "search_flights", config.SPECIALIST_MAX_STEPS),
    "Hotel Agent": ("🟢", "search_hotels", config.SPECIALIST_MAX_STEPS),
}
SAMPLE_LABELS = {"1": "Test 1 · Goa trip (fits)", "2": "Test 2 · ₹12,000 (over budget)",
                 "3": "Test 3 · Flight only"}

# ------------------------------------------------------------------ session state
defaults = {"request": SAMPLE_REQUESTS["1"], "events": [], "answer": None, "state": None}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def use_sample(n: str) -> None:
    st.session_state.request = SAMPLE_REQUESTS[n]


# ----------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("✈️ Travel Planner")
    model = config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else "mock (offline)"
    st.caption(f"LLM: **{model}**")
    st.subheader("Test requests")
    for n, label in SAMPLE_LABELS.items():
        st.button(label, key=f"sample_{n}", on_click=use_sample, args=(n,))
    st.subheader("Guardrails")
    st.markdown(f"- Supervisor MAX_STEPS: **{config.SUPERVISOR_MAX_STEPS}**\n"
                f"- Specialist MAX_STEPS: **{config.SPECIALIST_MAX_STEPS}**\n"
                f"- Budget retries: **{config.MAX_BUDGET_RETRIES}**\n"
                f"- Home city (if no origin): **{config.HOME_CITY}**")

# -------------------------------------------------------------------- main area
st.title("Multi-Agent Travel Planner")
st.caption("A Supervisor delegates to a Flight Agent and a Hotel Agent in parallel, "
           "checks the budget in code, and writes one trip plan.")

st.text_area("Trip request", key="request", height=90)
run_clicked = st.button("Plan trip", type="primary")

sup_ph = st.empty()
col_flight, col_hotel = st.columns(2)
flight_ph = col_flight.empty()
hotel_ph = col_hotel.empty()
final_ph = st.empty()


# --------------------------------------------------------------------- rendering
def agent_status(events: list[dict]) -> str:
    if not events:
        return "idle"
    last_type = events[-1]["type"]
    if last_type == "final":
        return "done"
    if last_type in ("max_steps", "error"):
        return "stopped"
    return "running"


STATUS_BADGE = {"idle": ":gray[○ idle]", "running": ":orange[● running]",
                "done": ":green[✔ done]", "stopped": ":red[⛔ stopped]"}


def result_label(tool: str, result) -> str:
    """One-line summary for a tool result."""
    if isinstance(result, dict):
        if "error" in result:
            return f"⚠️ {tool} → {result['error']}"
        if "total_display" in result:
            verdict = ("" if result.get("within_budget") is None else
                       " ✅ within budget" if result["within_budget"] else
                       f" ❌ over budget · retries left: {result.get('retries_left')}")
            return f"📦 {tool} → total {result['total_display']}{verdict}"
        if "options" in result:
            return f"📦 {tool} → {len(result['options'])} option(s)"
    if isinstance(result, str) and '"total_display"' in result:   # trimmed preview
        m = re.search(r'"total_display": "([^"]+)"', result)
        return f"📦 {tool} → total {m.group(1)}" if m else f"📦 {tool}"
    return f"📦 {tool} → result"


def draw_event(agent: str, e: dict, run_no: int) -> None:
    t = e["type"]
    if t == "start":
        if agent != "Supervisor":
            if run_no > 1:
                st.markdown(f"**↻ Run #{run_no}** — asked again for a cheaper option")
            else:
                st.markdown("**Run #1**")
        st.markdown(f"**Task:** {e['task']}")
    elif t == "step":
        st.caption(f"— step {e['step']} / {e['max_steps']} (MAX_STEPS) —")
    elif t == "thought":
        st.markdown(f"💭 {e['text']}")
    elif t == "parallel":
        st.info(f"⇉ Parallel in one step: **{' + '.join(e['tools'])}**")
    elif t == "tool_call":
        with st.expander(f"🔧 {e['tool']}"):
            st.json(e["args"])
    elif t == "tool_result":
        with st.expander(result_label(e["tool"], e["result"])):
            if isinstance(e["result"], (dict, list)):
                st.json(e["result"])
            else:
                st.text(str(e["result"]))
    elif t == "retry":
        st.warning(f"↻ Budget retry {e['retry']} of {e['max_retries']} → {e['tool']}")
    elif t == "final":
        if agent == "Supervisor":
            st.success(f"✅ Final trip plan written (step {e['step']}) — see below.")
        else:
            text = re.sub(r"SELECTION_JSON:.*", "", e["text"]).strip()
            st.success("Final answer")
            st.markdown(text)
            m = re.search(r"SELECTION_JSON:\s*(\{.*\})", e["text"])
            if m:
                st.code(m.group(1), language="json")
    elif t in ("max_steps", "error"):
        st.error(e.get("text", t))


def draw_panel(placeholder, agent: str, all_events: list[dict], height: int) -> None:
    icon, tools, _ = AGENTS[agent]
    events = [e for e in all_events if e["agent"] == agent]
    with placeholder.container(border=True):
        head, badge = st.columns([4, 1])
        head.markdown(f"#### {icon} {agent}")
        head.caption(f"tools: {tools}")
        badge.markdown(STATUS_BADGE[agent_status(events)])
        with st.container(height=height):
            if not events:
                st.caption("Not called yet." if agent != "Supervisor"
                           else "Waiting for a request…")
            run_no = 0
            for e in events:
                if e["type"] == "start":
                    run_no += 1
                draw_event(agent, e, run_no)


def draw_final(answer: str | None, state: dict | None, running: bool) -> None:
    with final_ph.container(border=True):
        st.markdown("### 🧾 Final trip plan")
        if answer is None:
            st.caption("Working…" if running else "The Supervisor's reply will appear here.")
            return
        cost = (state or {}).get("last_cost") or {}
        if cost:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total", inr(cost["total"]))
            if cost.get("budget") is not None:
                diff = cost["budget"] - cost["total"]
                c2.metric("Budget", inr(cost["budget"]))
                c3.metric("Under budget" if diff >= 0 else "Over budget", inr(abs(diff)),
                          delta="fits ✅" if diff >= 0 else "does not fit",
                          delta_color="normal" if diff >= 0 else "inverse")
            else:
                c2.metric("Budget", "—")
            c4.metric("Budget retries", f"{state.get('retries_used', 0)} / "
                                        f"{config.MAX_BUDGET_RETRIES}")
        st.markdown(answer)
        d = (state or {}).get("delegations", {})
        st.caption(f"Flight Agent calls: {d.get('flight_agent', 0)} · "
                   f"Hotel Agent calls: {d.get('hotel_agent', 0)} · "
                   f"Options checked: {len((state or {}).get('options_checked', []))}")


def draw_all(events: list[dict], answer, state, running: bool) -> None:
    draw_panel(sup_ph, "Supervisor", events, height=320)
    draw_panel(flight_ph, "Flight Agent", events, height=480)
    draw_panel(hotel_ph, "Hotel Agent", events, height=480)
    draw_final(answer, state, running)


# ----------------------------------------------------------------------- run it
if run_clicked and st.session_state.request.strip():
    listener = QueueListener()
    worker = threading.Thread(target=plan_trip,
                              args=(st.session_state.request.strip(), [listener]),
                              daemon=True)
    worker.start()

    events: list[dict] = []
    answer, state = None, None
    draw_all(events, None, None, running=True)
    with st.spinner("Agents are working…"):
        finished = False
        while not finished:
            try:
                batch = [listener.q.get(timeout=0.3)]
            except queue.Empty:
                if not worker.is_alive():
                    break
                continue
            while True:                       # drain whatever else arrived
                try:
                    batch.append(listener.q.get_nowait())
                except queue.Empty:
                    break
            for e in batch:
                if e["type"] == "done":
                    answer, state, finished = e["answer"], e["state"], True
                else:
                    events.append(e)
            draw_all(events, answer, state, running=not finished)

    st.session_state.events = events
    st.session_state.answer = answer
    st.session_state.state = state
else:
    draw_all(st.session_state.events, st.session_state.answer, st.session_state.state,
             running=False)