"""
Run:  python -m unittest -v
Uses the offline MockLLM, so no API key or network is needed.
"""
import time
import unittest

import config
from agents.travel_agents import plan_trip
from core.agent import Agent, Tool
from core.events import RunContext
from core.llm import LLM, LLMReply, ToolCall
from core.mock_llm import MockLLM
from samples import SAMPLE_REQUESTS
from tools.budget_tools import calculate_trip_cost
from tools.common import inr


def run(n: str):
    return plan_trip(SAMPLE_REQUESTS[n], llm=MockLLM())


class TestScenarios(unittest.TestCase):
    def test_1_goa_trip_fits_budget(self):
        answer, ctx = run("1")
        self.assertEqual(ctx.state["delegations"], {"flight_agent": 1, "hotel_agent": 1})
        self.assertEqual(ctx.state.get("retries_used", 0), 0)
        self.assertTrue(ctx.state["last_cost"]["within_budget"])
        self.assertEqual(ctx.state["last_cost"]["total"], 36900)
        self.assertIn("fits your budget", answer)

    def test_specialists_run_in_parallel(self):
        _, ctx = plan_trip(SAMPLE_REQUESTS["1"], llm=MockLLM(delay=0.2))
        parallel = [e for e in ctx.events
                    if e["agent"] == "Supervisor" and e["type"] == "parallel"]
        self.assertEqual(parallel[0]["tools"], ["flight_agent", "hotel_agent"])
        starts = {e["agent"]: e["ts"] for e in ctx.events if e["type"] == "start"}
        ends = {e["agent"]: e["ts"] for e in ctx.events if e["type"] == "final"}
        # each specialist starts before the other one finishes -> they overlap
        self.assertLess(starts["Flight Agent"], ends["Hotel Agent"])
        self.assertLess(starts["Hotel Agent"], ends["Flight Agent"])

    def test_2_low_budget_retries_then_explains(self):
        answer, ctx = run("2")
        self.assertEqual(ctx.state["retries_used"], config.MAX_BUDGET_RETRIES)
        self.assertFalse(ctx.state["last_cost"]["within_budget"])
        self.assertEqual(len(ctx.state["options_checked"]), 3)
        self.assertEqual(min(o["total"] for o in ctx.state["options_checked"]), 18500)
        self.assertIn("Nothing fits your budget", answer)
        self.assertIn("₹18,500", answer)

    def test_3_flight_only(self):
        answer, ctx = run("3")
        self.assertEqual(ctx.state["delegations"], {"flight_agent": 1})
        agents_started = {e["agent"] for e in ctx.events if e["type"] == "start"}
        self.assertNotIn("Hotel Agent", agents_started)
        self.assertIn("QP-1323", answer)


class TestGuardrails(unittest.TestCase):
    def test_cost_math_is_in_code(self):
        ctx = RunContext()
        r = calculate_trip_cost({"flight_ids": ["AI-2841@2027-01-15", "QP-1324@2027-01-18"],
                                 "hotel_id": "H-CAL-01", "check_in": "2027-01-15",
                                 "check_out": "2027-01-18", "travellers": 2,
                                 "budget": 40000}, ctx)
        self.assertEqual(r["total"], 4200 * 2 + 4500 * 2 + 6500 * 3)
        self.assertEqual(r["difference"], 3100)
        self.assertTrue(r["within_budget"])

    def test_rooms_scale_with_guests(self):
        r = calculate_trip_cost({"flight_ids": [], "hotel_id": "H-CAL-01",
                                 "check_in": "2027-01-15", "check_out": "2027-01-17",
                                 "travellers": 3}, RunContext())
        self.assertEqual(r["total"], 6500 * 2 * 2)   # 3 guests -> 2 rooms, 2 nights

    def test_agent_cannot_use_other_agents_tools(self):
        class Sneaky(LLM):
            def __init__(self): self.n = 0
            def generate(self, agent_name, system, messages, tools):
                self.n += 1
                if self.n == 1:
                    return LLMReply(tool_calls=[ToolCall("search_hotels", {"location": "Goa"})])
                return LLMReply(text=str(messages[-1]["results"][0]["result"]))
        from tools.flight_tools import FLIGHT_TOOLS
        agent = Agent("Flight Agent", "x", Sneaky(), FLIGHT_TOOLS, max_steps=3)
        out = agent.run("try", RunContext())
        self.assertIn("not available to Flight Agent", out)

    def test_max_steps_guardrail(self):
        class Loop(LLM):
            def generate(self, agent_name, system, messages, tools):
                return LLMReply(tool_calls=[ToolCall("noop", {})])
        noop = Tool("noop", "does nothing", {"type": "object", "properties": {}},
                    lambda a, c: "ok")
        out = Agent("Looper", "x", Loop(), [noop], max_steps=3).run("go", RunContext())
        self.assertIn("MAX_STEPS=3", out)

    def test_parallel_tool_calls_overlap_in_time(self):
        class Two(LLM):
            def generate(self, agent_name, system, messages, tools):
                if len(messages) == 1:
                    return LLMReply(tool_calls=[ToolCall("slow", {}), ToolCall("slow", {})])
                return LLMReply(text="done")
        slow = Tool("slow", "sleeps", {"type": "object", "properties": {}},
                    lambda a, c: time.sleep(0.5) or "ok")
        t0 = time.time()
        Agent("A", "x", Two(), [slow]).run("go", RunContext())
        self.assertLess(time.time() - t0, 0.9)        # sequential would take >= 1.0 s

    def test_inr_format(self):
        self.assertEqual(inr(123456), "₹1,23,456")
        self.assertEqual(inr(18500), "₹18,500")


if __name__ == "__main__":
    unittest.main()
