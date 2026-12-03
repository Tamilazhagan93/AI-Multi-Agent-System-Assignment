"""
The Agent class and agentAsTool() — the same pattern as the class code, in Python.

    Agent(name, instructions, tools, llm, max_steps)
        .run(task, ctx)      -> runs the think → call tools → observe loop, returns final text
        .agentAsTool(...)    -> wraps the agent so another agent can call it like a tool

Key behaviours
* Each agent can only execute the tools in its own `tools` list (enforced in code).
* If the LLM asks for several tools in ONE response, they run in parallel threads.
  This is how the Supervisor runs the Flight and Hotel agents at the same time.
* MAX_STEPS guardrail: the loop stops after max_steps LLM calls.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from core.events import RunContext
from core.llm import LLM, ToolCall


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                      # JSON schema of the arguments
    fn: Callable[[dict, RunContext], Any]  # fn(args, ctx) -> JSON-serialisable result


@dataclass
class Agent:
    name: str
    instructions: str
    llm: LLM
    tools: list[Tool] = field(default_factory=list)
    max_steps: int = 5

    # ------------------------------------------------------------------ run loop
    def run(self, task: str, ctx: RunContext) -> str:
        ctx.emit(self.name, "start", task=task)
        tool_map = {t.name: t for t in self.tools}
        messages: list[dict] = [{"role": "user", "text": task}]

        for step in range(1, self.max_steps + 1):
            ctx.emit(self.name, "step", step=step, max_steps=self.max_steps)
            reply = self.llm.generate(
                agent_name=self.name,
                system=self.instructions,
                messages=messages,
                tools=self.tools,
            )
            messages.append({"role": "assistant", "text": reply.text,
                             "tool_calls": reply.tool_calls, "raw": reply.raw})

            if not reply.tool_calls:                      # no tool requested -> done
                ctx.emit(self.name, "final", text=reply.text, step=step)
                return reply.text

            if reply.text:
                ctx.emit(self.name, "thought", text=reply.text)
            if len(reply.tool_calls) > 1:
                ctx.emit(self.name, "parallel",
                         tools=[c.name for c in reply.tool_calls])

            results = self._execute_tools(reply.tool_calls, tool_map, ctx)
            messages.append({"role": "tool", "results": results})

        # Guardrail hit
        msg = (f"[{self.name}] stopped: reached MAX_STEPS={self.max_steps} "
               "without a final answer.")
        ctx.emit(self.name, "max_steps", text=msg)
        return msg

    # --------------------------------------------------------- tool execution
    def _execute_tools(self, calls: list[ToolCall], tool_map: dict[str, Tool],
                       ctx: RunContext) -> list[dict]:
        def run_one(call: ToolCall) -> dict:
            ctx.emit(self.name, "tool_call", tool=call.name, args=call.args)
            tool = tool_map.get(call.name)
            if tool is None:   # an agent may only use ITS OWN tools
                result: Any = {"error": f"Tool '{call.name}' is not available to "
                                        f"{self.name}. Allowed: {list(tool_map)}"}
            else:
                try:
                    result = tool.fn(call.args or {}, ctx)
                except Exception as exc:  # report errors back to the LLM
                    result = {"error": f"{type(exc).__name__}: {exc}"}
            ctx.emit(self.name, "tool_result", tool=call.name, result=_preview(result))
            return {"id": call.id, "name": call.name, "result": result}

        if len(calls) == 1:
            return [run_one(calls[0])]
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:  # same step -> parallel
            return list(pool.map(run_one, calls))

    # ------------------------------------------------------------ agentAsTool
    def agentAsTool(self, tool_name: str | None = None,
                    description: str | None = None) -> Tool:
        """Expose this agent as a tool. The caller passes a plain-language `task`."""
        def call_agent(args: dict, ctx: RunContext) -> str:
            return self.run(args.get("task", ""), ctx)

        return Tool(
            name=tool_name or self.name.lower().replace(" ", "_"),
            description=description or f"Delegate a task to the {self.name}.",
            parameters={
                "type": "object",
                "properties": {"task": {"type": "string",
                                        "description": "Full task for the agent, "
                                                       "with every detail it needs."}},
                "required": ["task"],
            },
            fn=call_agent,
        )


def _preview(result: Any, limit: int = 1500) -> Any:
    """Trim very large results for the live UI (the LLM still gets the full value)."""
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return result if len(text) <= limit else text[:limit] + " …"
