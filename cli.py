"""
Run the planner from the terminal and print every agent step.

    python cli.py 1          # test request 1 (Goa trip, fits budget)
    python cli.py 2          # test request 2 (₹12,000 budget, retries then explains)
    python cli.py 3          # test request 3 (flight only)
    python cli.py "Plan a trip from Mumbai to Goa 20-23 Feb for 2 adults, budget ₹30,000"
"""
import json
import sys

from agents.travel_agents import plan_trip
from samples import SAMPLE_REQUESTS

COLORS = {"Supervisor": "\033[95m", "Flight Agent": "\033[94m", "Hotel Agent": "\033[92m"}
RESET = "\033[0m"


def printer(e: dict) -> None:
    if e["type"] == "done":
        return
    c = COLORS.get(e["agent"], "")
    t = e["type"]
    if t == "start":
        body = e["task"]
    elif t == "step":
        body = f"step {e['step']}/{e['max_steps']}"
    elif t == "tool_call":
        body = f"→ {e['tool']}({json.dumps(e['args'], ensure_ascii=False)})"
    elif t == "tool_result":
        r = e["result"]
        body = "← " + (r if isinstance(r, str) else json.dumps(r, ensure_ascii=False))[:300]
    elif t == "parallel":
        body = "⇉ parallel: " + ", ".join(e["tools"])
    elif t == "retry":
        body = f"↻ budget retry {e['retry']}/{e['max_retries']} via {e['tool']}"
    else:
        body = e.get("text", "")
    print(f"{c}[{e['agent']:<12}] {t:<11}{RESET} {body.replace(chr(10), ' ')[:400]}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "1"
    request = SAMPLE_REQUESTS.get(arg, arg)
    print(f"REQUEST: {request}\n")
    answer, _ = plan_trip(request, listeners=[printer])
    print("\n" + "=" * 70 + "\n" + answer)
