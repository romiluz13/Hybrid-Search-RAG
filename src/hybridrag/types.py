"""What the library returns, and the errors it raises."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Mode = Literal["hybrid", "vector", "text", "graph"]
Fusion = Literal["rank", "score"]


class HybridRAGError(Exception):
    """Base class for errors this library raises on purpose."""


class FilterError(HybridRAGError):
    """A filter uses an undeclared field or an unsupported operator."""


class NotReadyError(HybridRAGError):
    """The search indexes are missing, still building, or failed."""


class ConfigError(HybridRAGError):
    """A key, a service or a setting is missing."""


class IngestResult(BaseModel):
    source: str
    status: Literal["ready", "unchanged", "indexing", "busy", "failed"]
    chunks: int = 0
    searchable: int = 0
    error: str | None = None


class Document(BaseModel):
    """`status`: ready, indexing (a new version waits for the indexes), or outdated (embedded by another model)."""

    id: str
    source: str
    title: str | None = None
    status: str
    chunks: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime | None = None


class Hit(BaseModel):
    """One passage. `ranks` says where each search method placed it."""

    chunk_id: str
    source: str
    title: str | None = None
    heading: str | None = None
    position: int = 0
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    ranks: dict[str, int] = Field(default_factory=dict)


class Source(Hit):
    number: int


class Answer(BaseModel):
    """`citations` are source numbers that were checked; invented ones are in `removed_citations`.

    `model` is the model that replied, as its API reports it.
    """

    text: str
    sources: list[Source] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list)
    removed_citations: list[int] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    model: str | None = None


class Neighbor(BaseModel):
    source: str
    relation: str
    target: str
    chunk_id: str


class Memory(BaseModel):
    id: str
    text: str
    user: str
    created_at: datetime
    score: float = 0.0
