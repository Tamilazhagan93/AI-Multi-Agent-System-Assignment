# ✈️ Multi-Agent Travel Planner (Python + Gemini)

A **Supervisor agent** takes a customer's trip request. It hands flights and hotels to two
**specialist agents** that run **at the same time**, checks the total against the budget
**in code**, and replies with a single trip plan. A web UI shows every agent's steps live,
with the two specialists side by side.

Built on the class pattern (`ai_multi_agent_claude_node`): one `Agent` class plus
`agentAsTool()`, rewritten in Python. **No agent framework** (no LangChain, LangGraph or CrewAI),
only the plain `google-genai` SDK.

![Architecture](docs/architecture.png)

---

## 1. Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env        # macOS/Linux: cp .env.example .env
# put your key in .env → GEMINI_API_KEY=...

python server.py              # open http://localhost:8000
```

Click **Test 1 / Test 2 / Test 3** and then **Plan trip**.

**No API key yet?** Set `LLM_PROVIDER=mock` in `.env`. A rule-based stand-in
(`core/mock_llm.py`) then drives the same agents, tools and UI offline, which is useful for a demo
or for the tests.

Terminal version:

```bash
python cli.py 1      # Goa trip — fits the budget
python cli.py 2      # same trip, ₹12,000 — retries, then explains
python cli.py 3      # "Book a flight to Goa on 15 Jan." — Flight Agent only
python cli.py "Plan a trip from Mumbai to Goa 20-23 Feb for 2 adults, hotel in Baga, budget ₹30,000"
```

Tests (offline, no key needed): `python -m unittest -v`

---

## 2. The agents

| Agent | Job | Tools it may use | MAX_STEPS |
|---|---|---|---|
| **Supervisor** | Split the request into tasks, delegate them, check the budget, write the final plan | `flight_agent`, `hotel_agent` (both via `agentAsTool()`), `calculate_trip_cost` | 8 |
| **Flight Agent** | Find the cheapest flights that match the dates and time preference | `search_flights` | 4 |
| **Hotel Agent** | Find hotels that match location, dates and guest count | `search_hotels` | 4 |

Each agent can execute only the tools in its own list. `Agent._execute_tools` refuses any other
tool name and returns an error to the LLM (this is covered by a test).

---

## 3. How a request flows

```mermaid
sequenceDiagram
    participant UI as Web UI
    participant S as Supervisor
    participant F as Flight Agent
    participant H as Hotel Agent
    participant C as calculate_trip_cost (code)

    UI->>S: trip request
    par same step = parallel threads
        S->>F: flight_agent(task)
        F->>F: search_flights (outbound + return, also parallel)
        F-->>S: summary + SELECTION_JSON {flight_ids}
    and
        S->>H: hotel_agent(task)
        H->>H: search_hotels
        H-->>S: summary + SELECTION_JSON {hotel_id}
    end
    S->>C: IDs + dates + travellers + budget
    C-->>S: total, within_budget, retries_left, breakdown table
    alt over budget and retries_left > 0 (max 2)
        S->>H: "cheaper option" (or F: "cheapest, any time")
        S->>C: recalculate
    end
    S-->>UI: final plan (flights, hotel, cost table, total vs budget)
```

1. **Understand.** The Supervisor (Gemini) extracts origin, destination, dates, travellers, time
   preference, hotel area and budget. If no origin is given, it uses `HOME_CITY` (default Chennai)
   and says so.
2. **Delegate in parallel.** The Supervisor returns **two function calls in one response**.
   `Agent.run` sees more than one tool call and runs them in a `ThreadPoolExecutor`, so the Flight
   and Hotel agents work at the same time. A flight-only request returns one call, so only the
   Flight Agent runs.
3. **Specialists search.** Each specialist uses only its own tool and ends its reply with a
   machine-readable line, for example `SELECTION_JSON: {"hotel_id": "H-CAL-01"}`.
4. **Cost check in code.** The Supervisor passes only **IDs** to `calculate_trip_cost`. Python
   looks up the prices, works out rooms (`ceil(guests / max_guests_per_room)`), nights, the total
   and the over/under amount, and builds a ready-made markdown table. The LLM never adds numbers.
5. **Retry if over budget.** The Supervisor asks one specialist again for a cheaper option.
   `with_retry_limit` lets each specialist's first call through and counts every later call as a
   budget retry. A third retry is **refused in code**.
6. **Reply.** The reply covers the flights, the hotel, the cost table, and the total compared
   with the budget. If nothing fits, it says so and presents `closest_option` (the cheapest
   combination checked).

---

## 4. The 3 test requests (results with the bundled data)

The "Goa trip" used for tests 1 and 2 (see `samples.py`):

> Plan a trip from Chennai to Goa for 2 adults, 15 Jan to 18 Jan. We prefer morning flights.
> Hotel near Calangute Beach. Budget ₹40,000.

| # | Request | What happens | Result |
|---|---|---|---|
| 1 | Goa trip, ₹40,000 | Flight + Hotel in parallel → cost check | AI-2841 + QP-1324 (morning) ₹17,400 + Calangute Bay Resort ₹19,500 = **₹36,900 ✅** (₹3,100 under) |
| 2 | Same trip, ₹12,000 | ₹36,900 over → **retry 1** hotel cheaper → ₹23,100 over → **retry 2** flights any time → ₹18,500 over → stop | "Nothing fits your budget", closest option **₹18,500** |
| 3 | "Book a flight to Goa on 15 Jan." | Only the Flight Agent is called (home city Chennai assumed) | QP-1323, **₹3,100** |

With real Gemini the wording varies, and the model may pick a different specialist to retry
first. The retry cap, the tool permissions and all the arithmetic are enforced in code, so they
don't change.

---

## 5. Project structure

```
travel-planner/
├── core/
│   ├── agent.py          # Agent class, run loop, MAX_STEPS, parallel tool calls, agentAsTool()
│   ├── llm.py            # Gemini adapter (function calling) + make_llm()
│   ├── mock_llm.py       # offline rule-based LLM for demos/tests
│   └── events.py         # RunContext: live step events + per-request shared state
├── agents/
│   └── travel_agents.py  # prompts, the 3 agents, retry guard, plan_trip()
├── tools/
│   ├── flight_tools.py   # search_flights          (Flight Agent only)
│   ├── hotel_tools.py    # search_hotels           (Hotel Agent only)
│   ├── budget_tools.py   # calculate_trip_cost     (Supervisor) — all arithmetic
│   └── common.py         # date parsing, airport codes, ₹ formatting
├── data/                 # mock flights (daily schedules) and hotels
├── web/index.html        # live UI (EventSource, no build step)
├── server.py             # stdlib HTTP server + Server-Sent Events
├── cli.py                # terminal runner
├── samples.py            # the 3 test requests
├── tests/test_planner.py # 10 tests: scenarios, parallelism, guardrails
└── docs/architecture.svg / .png, ui_screenshot.png
```

---

## 6. Key code, in short

**Parallel delegation** (`core/agent.py`):

```python
if len(calls) == 1:
    return [run_one(calls[0])]
with ThreadPoolExecutor(max_workers=len(calls)) as pool:   # same step -> parallel
    return list(pool.map(run_one, calls))
```

**agentAsTool()** turns an agent into a tool that takes a `task` string:

```python
flight_tool = build_flight_agent(llm).agentAsTool("flight_agent", "Flight specialist …")
supervisor  = Agent("Supervisor", instructions, llm,
                    tools=[with_retry_limit(flight_tool), with_retry_limit(hotel_tool),
                           *BUDGET_TOOLS], max_steps=8)
```

**MAX_STEPS guardrail.** After `max_steps` LLM calls without a final answer, the agent stops and
reports it. The UI shows it as a red ⛔ step.

---

## 7. Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `mock` |
| `GEMINI_API_KEY` | — | your key from Google AI Studio |
| `GEMINI_MODEL` | `gemini-3.5-flash` | any Gemini model that supports function calling |
| `SUPERVISOR_MAX_STEPS` / `SPECIALIST_MAX_STEPS` | 8 / 4 | step guardrails |
| `MAX_BUDGET_RETRIES` | 2 | cheaper-option retries |
| `HOME_CITY` | Chennai | origin used when the request has none |
| `PORT` | 8000 | web server port |
| `MOCK_DELAY_SECONDS` | 0.6 | slows the mock so the live UI is easy to watch |

**Notes**
- Flights and hotels come from mock JSON data. Every flight runs daily, so any date works.
  To use real APIs, swap the body of `search_flights` / `search_hotels`; the agents don't change.
- The planner does not book anything. It ends by asking the customer to confirm.
- On the Gemini free tier, `429` / `503` responses are retried with backoff in `core/llm.py`.
