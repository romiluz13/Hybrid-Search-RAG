"""One filter language, compiled for both $vectorSearch and $search.

Filters look like MongoDB queries on metadata: {"year": {"$gte": 2024}, "category": "report"}.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .types import FilterError

RANGE = {"$gt": "gt", "$gte": "gte", "$lt": "lt", "$lte": "lte"}
OPERATORS = {"$eq", "$ne", "$in", "$nin", *RANGE}
Scalar = str | int | float | bool | datetime


def normalize(filter: Mapping[str, Any] | None, fields: Sequence[str]) -> list[dict[str, Any]]:
    """Validate a filter and return it as a list of conditions that must all hold."""
    conditions: list[dict[str, Any]] = []
    for key, value in (filter or {}).items():
        if key in ("$and", "$or"):
            if not isinstance(value, Sequence) or isinstance(value, str) or not value:
                raise FilterError(f"{key} needs a non-empty list of filters")
            branches = [normalize(branch, fields) for branch in value]
            if not all(branches):
                raise FilterError(f"{key} contains an empty filter")
            conditions.append({"op": key, "branches": branches})
            continue
        if key.startswith("$"):
            raise FilterError(f"{key} is not supported in filters")
        if key not in fields:
            declared = ", ".join(fields) or "none"
            raise FilterError(
                f"'{key}' is not a declared filter field (declared: {declared}). "
                "Add it to FILTER_FIELDS and run `hybridrag setup`."
            )
        tests = value if isinstance(value, Mapping) else {"$eq": value}
        if not tests:
            raise FilterError(f"the filter on '{key}' is empty")
        for op, operand in tests.items():
            if op not in OPERATORS:
                raise FilterError(
                    f"{op} is not supported in filters (use {', '.join(sorted(OPERATORS))})"
                )
            many = op in ("$in", "$nin")
            if many and (not isinstance(operand, list | tuple) or not operand):
                raise FilterError(f"{op} on '{key}' needs a non-empty list")
            for item in operand if many else [operand]:
                if not isinstance(item, Scalar):
                    raise FilterError(
                        f"'{key}' can only be compared with text, numbers, dates or booleans"
                    )
                if op in RANGE and isinstance(item, bool | str):
                    raise FilterError(f"{op} on '{key}' needs a number or a date")
            conditions.append({"op": op, "field": key, "value": list(operand) if many else operand})
    return conditions


def to_mql(conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For $match and for the `filter` of $vectorSearch."""
    compiled = []
    for c in conditions:
        if c["op"] in ("$and", "$or"):
            compiled.append({c["op"]: [{"$and": to_mql(branch)} for branch in c["branches"]]})
        else:
            compiled.append({f"metadata.{c['field']}": {c["op"]: c["value"]}})
    return compiled


def to_search(conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For the `compound.filter` of $search."""
    compiled = []
    for c in conditions:
        if c["op"] == "$and":
            compiled.append(
                {"compound": {"filter": [x for b in c["branches"] for x in to_search(b)]}}
            )
        elif c["op"] == "$or":
            should = [{"compound": {"filter": to_search(branch)}} for branch in c["branches"]]
            compiled.append({"compound": {"should": should, "minimumShouldMatch": 1}})
        else:
            path, op, value = f"metadata.{c['field']}", c["op"], c["value"]
            if op in RANGE:
                compiled.append({"range": {"path": path, RANGE[op]: value}})
            elif op == "$eq":
                compiled.append({"equals": {"path": path, "value": value}})
            else:
                options = value if isinstance(value, list) else [value]
                equal = [{"equals": {"path": path, "value": item}} for item in options]
                if op == "$in":
                    compiled.append({"compound": {"should": equal, "minimumShouldMatch": 1}})
                else:
                    compiled.append({"compound": {"mustNot": equal}})
    return compiled


def check_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata keys must be plain names, so they can never be read as operators or paths."""
    for key in metadata:
        if not isinstance(key, str) or not key or "." in key or "$" in key or "\x00" in key:
            raise FilterError(f"metadata key {key!r} must be a plain name without '.' or '$'")
    return dict(metadata)


@dataclass(frozen=True)
class Where:
    """What a caller may see: one workspace, their scope and their filter. Every read goes through this."""

    workspace: str
    conditions: list[dict[str, Any]]
    unfinished: tuple[str, ...] = ()  # versions that are being ingested and must not be seen yet

    def mql(self) -> dict[str, Any]:
        hidden = [{"ingest_id": {"$nin": list(self.unfinished)}}] if self.unfinished else []
        return {"$and": [{"workspace": {"$eq": self.workspace}}, *hidden, *to_mql(self.conditions)]}

    def search(self) -> list[dict[str, Any]]:
        workspace = {"equals": {"path": "workspace", "value": self.workspace}}
        hidden = {"in": {"path": "ingest_id", "value": list(self.unfinished)}}
        return [
            workspace,
            *([{"compound": {"mustNot": [hidden]}}] if self.unfinished else []),
            *to_search(self.conditions),
        ]
