"""Measure retrieval on your own questions: recall, nDCG and MRR per search mode."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .types import Mode

if TYPE_CHECKING:
    from .rag import HybridRAG


def load(path: str | Path) -> list[dict[str, Any]]:
    """One JSON object per line: {"query": "...", "relevant": ["source.md"], "filter": {...}}. Filter is optional."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or not all(row.get("query") and row.get("relevant") for row in rows):
        raise ValueError("every line needs a query and a non-empty list of relevant sources")
    return rows


def score(found: Sequence[str], relevant: set[str], k: int) -> dict[str, float]:
    ranks = [i for i, source in enumerate(found[:k]) if source in relevant]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "recall": len(ranks) / len(relevant),
        "ndcg": sum(1 / math.log2(i + 2) for i in ranks) / ideal,
        "mrr": 1 / (ranks[0] + 1) if ranks else 0.0,
    }


async def evaluate(
    rag: HybridRAG,
    questions: Iterable[dict[str, Any]],
    modes: Sequence[Mode] = ("vector", "text", "hybrid"),
    k: int = 10,
    **options: Any,
) -> dict[str, dict[str, float]]:
    questions = list(questions)
    gate = asyncio.Semaphore(8)

    async def one(question: dict[str, Any], mode: Mode) -> dict[str, float]:
        async with gate:
            hits = await rag.search(
                question["query"],
                mode=mode,
                k=min(200, k * 5),
                filter=question.get("filter"),
                **options,
            )
        return score(list(dict.fromkeys(h.source for h in hits)), set(question["relevant"]), k)

    report = {}
    for mode in modes:
        scores = await asyncio.gather(*(one(q, mode) for q in questions))
        report[mode] = {
            m: round(sum(s[m] for s in scores) / len(scores), 4) for m in ("recall", "ndcg", "mrr")
        }
        report[mode]["questions"] = len(scores)
    return report
