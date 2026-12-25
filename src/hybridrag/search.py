"""The aggregation pipelines behind each search mode. Pure functions: easy to read, copy and test."""

from __future__ import annotations

import re
from typing import Any

from .filters import Where
from .store import TEXT_INDEX, Store
from .types import Fusion

# One token of the standard analyzer: a word, or a single character of a script without spaces.
_TOKEN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|\w+")
MAX_TERMS = 500  # $search refuses a query with more than 1,024 terms


def vector_stage(
    store: Store, text: str, vector: list[float] | None, where: Where, limit: int
) -> dict[str, Any]:
    return {
        "$vectorSearch": {
            "index": store.vector_index,
            **store.vector_query(text, vector),
            "filter": where.mql(),
            "numCandidates": min(10_000, max(100, limit * 20)),
            "limit": limit,
        }
    }


def text_stages(text: str, where: Where, limit: int) -> list[dict[str, Any]]:
    terms = list(dict.fromkeys(_TOKEN.findall(text)))
    if len(terms) > MAX_TERMS:
        text = " ".join(terms[:MAX_TERMS])
    return [
        {
            "$search": {
                "index": TEXT_INDEX,
                "compound": {
                    "must": [{"text": {"query": text, "path": "text"}}],
                    "filter": where.search(),
                },
            }
        },
        {"$limit": limit},
    ]


def fuse(
    vector: dict[str, Any], text: list[dict[str, Any]], fusion: Fusion, weight: float, limit: int
) -> list[dict[str, Any]]:
    """Let MongoDB run both searches and merge them."""
    pipelines = {"vector": [vector], "text": text}
    if fusion == "rank":
        stage = {
            "$rankFusion": {
                "input": {"pipelines": pipelines},
                "combination": {"weights": {"vector": weight, "text": 1 - weight}},
                "scoreDetails": True,
            }
        }
    else:
        # The weights are an expression on purpose: MongoDB 9.0.9 ignores `weights` for some normalizations.
        stage = {
            "$scoreFusion": {
                "input": {"pipelines": pipelines, "normalization": "sigmoid"},
                "combination": {
                    "method": "expression",
                    "expression": {
                        "$add": [
                            {"$multiply": ["$$vector", weight]},
                            {"$multiply": ["$$text", 1 - weight]},
                        ]
                    },
                },
                "scoreDetails": True,
            }
        }
    return [
        stage,
        {"$limit": limit},
        {"$addFields": {"score": {"$meta": "score"}, "details": {"$meta": "scoreDetails"}}},
    ]


def visible(where: Where) -> list[dict[str, Any]]:
    """Check every result against the live data.

    Search indexes lag a moment behind the collection. Matching again here means a chunk that was just
    deleted, replaced or moved to another tenant is never returned.
    """
    current = "$document.current_ingest_id"
    position = {
        "$filter": {
            "input": {"$objectToArray": "$positions"},
            "cond": {"$eq": ["$$this.k", current]},
        }
    }
    return [
        {"$match": where.mql()},
        {
            "$lookup": {
                "from": "documents",
                "localField": "document_id",
                "foreignField": "_id",
                "pipeline": [{"$project": {"current_ingest_id": 1, "title": 1}}],
                "as": "document",
            }
        },
        {"$set": {"document": {"$first": "$document"}}},
        {"$match": {"$expr": {"$in": [current, "$ingest_ids"]}}},
        {
            "$set": {
                "title": "$document.title",
                "position": {"$first": {"$map": {"input": position, "in": "$$this.v"}}},
            }
        },
        {"$project": {"vectors": 0, "document": 0, "ingest_ids": 0, "positions": 0}},
    ]


def ranks(rows: list[dict[str, Any]], mode: str) -> list[dict[str, int]]:
    """Where each method placed each row. $scoreFusion reports only scores, so places are counted here."""
    if mode != "hybrid":
        return [{mode: place} for place in range(1, len(rows) + 1)]
    found: list[dict[str, int]] = [{} for _ in rows]
    scores: dict[str, list[tuple[float, int]]] = {}
    for i, row in enumerate(rows):
        for d in (row.get("details") or {}).get("details", []):
            name, rank = d["inputPipelineName"], d.get("rank")
            if isinstance(rank, int) and rank > 0:
                found[i][name] = rank
            elif rank is None and d.get("inputPipelineRawScore"):
                scores.setdefault(name, []).append((-d["inputPipelineRawScore"], i))
    for name, scored in scores.items():
        for place, (_, i) in enumerate(sorted(scored), 1):
            found[i][name] = place
    return found


def native_rerank(text: str, model: str, limit: int) -> list[dict[str, Any]]:
    """MongoDB's own $rerank stage: Atlas only, MongoDB 9.0 or later, enabled in the project settings."""
    return [
        {
            "$rerank": {
                "query": {"text": text},
                "path": "text",
                "numDocsToRerank": limit,
                "model": model,
            }
        },
        {"$addFields": {"score": {"$meta": "score"}}},
    ]
