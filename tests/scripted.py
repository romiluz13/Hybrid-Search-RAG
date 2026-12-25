"""A model that replays a script, for tests about what the library does with a model's output."""

from collections.abc import AsyncIterator
from typing import Any

from hybridrag.llm import ToolCall


class ScriptedLLM:
    """`turns` holds texts and lists of (tool, arguments); `relations` maps a phrase to its relations."""

    def __init__(
        self,
        *turns: str | list[tuple[str, dict[str, Any]]],
        relations: dict[str, list[tuple[str, str, str]]] | None = None,
    ):
        self.turns = list(turns)
        self.relations = relations or {}
        self.seen: list[Any] = []
        self.extracted: list[str] = []

    def chat(self, system: str, tools: Any = ()) -> "ScriptedLLM":
        self.seen.append(("system", system))
        self.calls: list[ToolCall] = []
        self.text, self.model = "", "scripted"
        return self

    def user(self, text: str) -> None:
        self.seen.append(("user", text))

    def assistant(self, text: str) -> None:
        self.seen.append(("assistant", text))

    def results(self, outputs: list[tuple[ToolCall, str]]) -> None:
        self.seen.extend(("tool", output) for _, output in outputs)

    async def turn(self, tools: bool = True) -> AsyncIterator[str]:
        step = self.turns.pop(0)
        self.calls, self.text = [], ""
        if isinstance(step, str):
            self.text = step
            for word in step.split(" "):
                yield word + " "
        else:
            assert tools, "the model was told not to use tools"
            self.calls = [ToolCall(id=str(i), name=n, arguments=a) for i, (n, a) in enumerate(step)]

    async def extract(self, system: str, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.extracted.append(text)
        found = [r for phrase, rows in self.relations.items() if phrase in text for r in rows]
        return {
            "relations": [
                dict(zip(("source", "relation", "target"), r, strict=True)) for r in found
            ]
        }
