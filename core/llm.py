"""
LLM adapters. Agents talk to a small neutral interface:

    llm.generate(agent_name, system, messages, tools) -> LLMReply(text, tool_calls, raw)

Message format used by Agent:
    {"role": "user", "text": "..."}
    {"role": "assistant", "text": "...", "tool_calls": [ToolCall], "raw": <provider object>}
    {"role": "tool", "results": [{"id", "name", "result"}]}
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import config


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None   # provider-native message, re-sent as-is (keeps Gemini thought signatures)


class LLM:
    def generate(self, agent_name: str, system: str, messages: list[dict],
                 tools: list) -> LLMReply:
        raise NotImplementedError


# ---------------------------------------------------------------------- Gemini
def _to_gemini_schema(schema: Any) -> Any:
    """JSON-schema types are lowercase; the Gemini Schema enum wants uppercase."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.upper()
            else:
                out[k] = _to_gemini_schema(v)
        return out
    if isinstance(schema, list):
        return [_to_gemini_schema(v) for v in schema]
    return schema


class GeminiLLM(LLM):
    def __init__(self, model: str = config.GEMINI_MODEL, api_key: str = config.GEMINI_API_KEY):
        from google import genai  # imported lazily so mock mode needs no SDK
        from google.genai import types
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env "
                               "(or run with LLM_PROVIDER=mock).")
        self.types = types
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def _contents(self, messages: list[dict]) -> list:
        t = self.types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(t.Content(role="user", parts=[t.Part(text=m["text"])]))
            elif m["role"] == "assistant":
                if m.get("raw") is not None:
                    contents.append(m["raw"])
                else:
                    parts = [t.Part(text=m["text"])] if m.get("text") else []
                    parts += [t.Part(function_call=t.FunctionCall(name=c.name, args=c.args))
                              for c in m.get("tool_calls", [])]
                    contents.append(t.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                parts = []
                for r in m["results"]:
                    result = r["result"]
                    if not isinstance(result, dict):
                        result = {"result": result}
                    parts.append(t.Part(function_response=t.FunctionResponse(
                        id=r.get("id"), name=r["name"], response=result)))
                contents.append(t.Content(role="user", parts=parts))
        return contents

    def generate(self, agent_name, system, messages, tools):
        t = self.types
        declarations = [t.FunctionDeclaration(name=tool.name, description=tool.description,
                                              parameters=_to_gemini_schema(tool.parameters))
                        for tool in tools]
        cfg = t.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            tools=[t.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._call_with_retry(self._contents(messages), cfg)

        content = resp.candidates[0].content if resp.candidates else None
        text_parts, calls = [], []
        for part in (content.parts if content and content.parts else []):
            if getattr(part, "function_call", None):
                fc = part.function_call
                calls.append(ToolCall(name=fc.name, args=dict(fc.args or {}),
                                      id=fc.id or uuid.uuid4().hex[:8]))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                text_parts.append(part.text)
        return LLMReply(text="".join(text_parts).strip(), tool_calls=calls, raw=content)

    def _call_with_retry(self, contents, cfg, attempts: int = 4):
        delay = 2.0
        for i in range(attempts):
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=contents, config=cfg)
            except Exception as exc:  # 429 / 503 on the free tier are common
                msg = str(exc)
                if i == attempts - 1 or not any(c in msg for c in ("429", "503", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    raise
                time.sleep(delay)
                delay *= 2


def make_llm() -> LLM:
    if config.LLM_PROVIDER == "mock":
        from core.mock_llm import MockLLM
        return MockLLM(delay=config.MOCK_DELAY_SECONDS)
    return GeminiLLM()


def as_json(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
