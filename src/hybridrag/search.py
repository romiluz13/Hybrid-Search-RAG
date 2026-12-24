"""The aggregation pipelines behind each search mode. Pure functions: easy to read, copy and test."""

from __future__ import annotations

from typing import Any

from . import filters
from .store import TEXT_INDEX, Store
from .types import Fusion


def vector_stage(
    store: Store,
    text: str,
    vector: list[float] | None,
    workspace: str,
    conditions: list[dict[str, Any]],
    limit: int,
) -> dict[str, Any]:
    return {
        "$vectorSearch": {
            "index": store.vector_index,
            **store.vector_query(text, vector),
            "filter": {"$and": [{"workspace": {"$eq": workspace}}, *filters.to_mql(conditions)]},
            "numCandidates": min(10_000, max(100, limit * 20)),
            "limit": limit,
        }
    }


def text_stages(
    text: str, workspace: str, conditions: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    return [
        {
            "$search": {
                "index": TEXT_INDEX,
                "compound": {
                    "must": [{"text": {"query": text, "path": "text"}}],
                    "filter": [
                        {"equals": {"path": "workspace", "value": workspace}},
                        *filters.to_search(conditions),
                    ],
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


def visible(workspace: str, conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check every result against the live data.

    Search indexes lag a moment behind the collection. Matching again here means a chunk that was just
    deleted, replaced or moved to another tenant is never returned.
    """
    return [
        {"$match": {"$and": [{"workspace": workspace}, *filters.to_mql(conditions)]}},
        {
            "$lookup": {
                "from": "documents",
                "localField": "document_id",
                "foreignField": "_id",
                "pipeline": [{"$project": {"current_ingest_id": 1}}],
                "as": "document",
            }
        },
        {"$match": {"$expr": {"$in": [{"$first": "$document.current_ingest_id"}, "$ingest_ids"]}}},
        {"$project": {"embedding": 0, "document": 0, "ingest_ids": 0}},
    ]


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
