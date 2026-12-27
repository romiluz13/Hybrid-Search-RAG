"""Measure retrieval on your own questions: recall, nDCG and MRR per search mode."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .types import Mode

if TYPE_CHECKING:
    from .rag import HybridRAG


def load(path: str | Path) -> list[dict[str, Any]]:
    """One JSON object per line: {"query": "...", "relevant": ["source.md"], "filter": {...}}. Filter is optional.

    "relevant" may also map each source to a grade, as in {"guide.md": 2, "faq.md": 1}.
    """
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or not all(
        row.get("query") and _names_an_answer(row.get("relevant")) for row in rows
    ):
        raise ValueError(
            "every line needs a query and at least one relevant source: a list of names, "
            "or names with whole-number grades, one of them above 0"
        )
    return rows


def _names_an_answer(relevant: Any) -> bool:
    if not isinstance(relevant, dict):
        return isinstance(relevant, list) and bool(relevant)
    grades = relevant.values()
    return all(isinstance(g, int) for g in grades) and any(g > 0 for g in grades)


def score(
    found: Sequence[str], relevant: Collection[str] | Mapping[str, int], k: int
) -> dict[str, float]:
    """`relevant` names the sources that answer a question, or maps each to its grade.

    nDCG is the one of trec_eval, which BEIR uses: the gain of a source is its grade. A name without a grade
    has grade 1, and grade 0 means not relevant.
    """
    grades = relevant if isinstance(relevant, Mapping) else dict.fromkeys(relevant, 1)
    gains = {source: grade for source, grade in grades.items() if grade > 0}
    hits = [(i, gains[source]) for i, source in enumerate(found[:k]) if source in gains]
    best = sorted(gains.values(), reverse=True)[:k]
    ideal = sum(gain / math.log2(i + 2) for i, gain in enumerate(best))
    return {
        "recall": len(hits) / (len(gains) or 1),
        "ndcg": sum(gain / math.log2(i + 2) for i, gain in hits) / (ideal or 1),
        "mrr": 1 / (hits[0][0] + 1) if hits else 0.0,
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
        return score(list(dict.fromkeys(h.source for h in hits)), question["relevant"], k)

    report = {}
    for mode in modes:
        scores = await asyncio.gather(*(one(q, mode) for q in questions))
        report[mode] = {
            m: round(sum(s[m] for s in scores) / len(scores), 4) for m in ("recall", "ndcg", "mrr")
        }
        report[mode]["questions"] = len(scores)
    return report
