"""Language models: Claude, or any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, and others)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .config import Settings
from .types import ConfigError, HybridRAGError

MAX_TOKENS = 16_000


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]


class Chat(Protocol):
    """One conversation. After `turn()` finishes, `text` and `calls` hold what the model said.

    `model` is the model that replied. It can differ from the one you asked for, if the API used a fallback.
    """

    model: str | None
    text: str
    calls: list[ToolCall]

    def user(self, text: str) -> None: ...
    def assistant(self, text: str) -> None: ...
    def results(self, outputs: list[tuple[ToolCall, str]]) -> None: ...
    def turn(self, tools: bool = True) -> AsyncIterator[str]: ...


class LLM(Protocol):
    """Pass your own to `HybridRAG(llm=...)`."""

    def chat(self, system: str, tools: Sequence[Tool] = ()) -> Chat: ...

    async def extract(self, system: str, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return data that matches a JSON schema."""
        ...


def connect(settings: Settings) -> LLM:
    provider = settings.llm_provider or (
        "anthropic"
        if settings.anthropic_api_key
        else "openai"
        if settings.openai_api_key or settings.openai_base_url
        else None
    )
    if provider == "anthropic":
        return Claude(settings)
    if provider == "openai":
        if not settings.llm_model:
            raise ConfigError("set LLM_MODEL to a model your OpenAI-compatible endpoint serves")
        return OpenAICompatible(settings)
    raise ConfigError(
        "no LLM is configured. Set ANTHROPIC_API_KEY, or OPENAI_API_KEY and LLM_MODEL, "
        "or OPENAI_BASE_URL and LLM_MODEL for a local model. Search works without one."
    )


def _secret(value: Any) -> str | None:
    return value.get_secret_value() if value else None


def _parse(raw: str, stopped: str | None) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise HybridRAGError(f"the model did not return valid JSON (stopped: {stopped})") from error


class Claude:
    def __init__(self, settings: Settings):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(
            api_key=_secret(settings.anthropic_api_key), base_url=settings.anthropic_base_url
        )
        self.options: dict[str, Any] = {
            "model": settings.llm_model or "claude-sonnet-5-6",
            "max_tokens": MAX_TOKENS,
        }
        if self.options["model"].startswith(
            ("claude-opus-5", "claude-sonnet-5-", "claude-fable-5")
        ):
            # If a safety classifier declines a request, the API retries it on another Claude model.
            self.options |= {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    async def close(self) -> None:
        await self.client.close()

    def chat(self, system: str, tools: Sequence[Tool] = ()) -> Chat:
        return _ClaudeChat(self, system, tools)

    async def extract(self, system: str, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        async with self.client.beta.messages.stream(
            **self.options,
            system=system,
            messages=[{"role": "user", "content": text}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        ) as stream:
            message = await stream.get_final_message()
        if message.stop_reason != "end_turn":
            raise HybridRAGError(f"the model stopped early: {message.stop_reason}")
        return _parse(
            "".join(b.text for b in message.content if b.type == "text"), message.stop_reason
        )


class _ClaudeChat:
    def __init__(self, llm: Claude, system: str, tools: Sequence[Tool]):
        self.llm, self.system, self.text, self.calls = llm, system, "", []
        self.model: str | None = None
        self.messages: list[Any] = []
        self.tools = [
            {"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools
        ]

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def results(self, outputs: list[tuple[ToolCall, str]]) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": c.id, "content": o} for c, o in outputs
                ],
            }
        )

    async def turn(self, tools: bool = True) -> AsyncIterator[str]:
        extra: dict[str, Any] = {}
        if self.tools:
            extra = {"tools": self.tools, "tool_choice": {"type": "auto" if tools else "none"}}
        async with self.llm.client.beta.messages.stream(
            **self.llm.options,
            **extra,
            system=self.system,
            messages=self.messages,
            cache_control={"type": "ephemeral"},
        ) as stream:
            async for text in stream.text_stream:
                yield text
            message = await stream.get_final_message()
        if message.stop_reason not in ("end_turn", "tool_use", "stop_sequence"):
            raise HybridRAGError(f"the model stopped early: {message.stop_reason}")
        # The full content goes back unchanged: thinking blocks are only valid that way.
        self.messages.append({"role": "assistant", "content": message.content})
        self.model = message.model
        self.text = "".join(b.text for b in message.content if b.type == "text")
        self.calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in message.content if b.type == "tool_use"
        ]


class OpenAICompatible:
    def __init__(self, settings: Settings):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            api_key=_secret(settings.openai_api_key) or "not-needed",
            base_url=settings.openai_base_url,
        )
        self.options: dict[str, Any] = {"model": settings.llm_model}
        if settings.llm_reasoning_effort:
            self.options["reasoning_effort"] = settings.llm_reasoning_effort

    async def close(self) -> None:
        await self.client.close()

    def chat(self, system: str, tools: Sequence[Tool] = ()) -> Chat:
        return _OpenAIChat(self, system, tools)

    async def extract(self, system: str, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = await self.client.chat.completions.create(
            **self.options,
            max_completion_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": schema},
            },
        )
        choice = response.choices[0]
        return _parse(choice.message.content or "", choice.finish_reason)


class _OpenAIChat:
    def __init__(self, llm: OpenAICompatible, system: str, tools: Sequence[Tool]):
        self.llm, self.text, self.calls = llm, "", []
        self.model: str | None = None
        self.messages: list[Any] = [{"role": "system", "content": system}]
        self.tools = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.schema},
            }
            for t in tools
        ]

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def results(self, outputs: list[tuple[ToolCall, str]]) -> None:
        self.messages += [{"role": "tool", "tool_call_id": c.id, "content": o} for c, o in outputs]

    async def turn(self, tools: bool = True) -> AsyncIterator[str]:
        extra: dict[str, Any] = (
            {"tools": self.tools, "tool_choice": "auto" if tools else "none"} if self.tools else {}
        )
        text, reason = "", None
        partial: dict[int, dict[str, str]] = {}
        stream = await self.llm.client.chat.completions.create(
            **self.llm.options,
            **extra,
            max_completion_tokens=MAX_TOKENS,
            messages=self.messages,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice, self.model = chunk.choices[0], chunk.model
            reason = choice.finish_reason or reason
            if choice.delta.content:
                text += choice.delta.content
                yield choice.delta.content
            for piece in choice.delta.tool_calls or []:
                call = partial.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                call["id"] = piece.id or call["id"]
                if piece.function:
                    call["name"] += piece.function.name or ""
                    call["arguments"] += piece.function.arguments or ""
        if reason not in ("stop", "tool_calls"):
            raise HybridRAGError(f"the model stopped early: {reason}")
        self.text, self.calls = text, []
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if partial:
            message["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                }
                for c in partial.values()
            ]
            for c in partial.values():
                try:
                    arguments = json.loads(c["arguments"] or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                self.calls.append(
                    ToolCall(c["id"], c["name"], arguments if isinstance(arguments, dict) else {})
                )
        self.messages.append(message)
