"""The MongoDB layout: collections, search indexes, and whether they are ready.

documents  one per source, with the ingest that readers should see (`current_ingest_id`)
chunks     the text that is searched, once
relations  one row per relation found in a chunk (graph)
memories   facts remembered for a user
messages   conversation turns
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import re
import time
from collections.abc import Iterator
from typing import Any

from pymongo import ASCENDING, AsyncMongoClient
from pymongo.errors import CollectionInvalid, OperationFailure
from pymongo.operations import SearchIndexModel

from .config import Settings
from .types import ConfigError, NotReadyError

TEXT_INDEX = "chunks_text"
REMEMBER_READY = 60.0
# How a server says it has no Search: SearchNotEnabled, CommandNotSupported (7.0 outside Atlas), and an
# unknown stage. Any other failure, such as overload or a missing permission, says nothing about Search.
NO_SEARCH = (31082, 115, 40324)
# Seconds before each question to the vector index while waiting for new text. With automated embeddings
# every question is an embedding request, and a Voyage key without a payment method allows 3 a minute.
# New text is usually there within 3 seconds, and the longest pause leaves requests for the text itself.
PAUSES = (0, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2)
PAUSES_AUTO = (3, 6, 18, 30)
OVERLOADED = "the database is overloaded and refused the request; try again in a moment"


def overloaded(error: Exception) -> bool:
    """Whether MongoDB shed the request. The driver has already retried what is safe to retry.

    Only an answer from the server counts. PyMongo also puts the label on a refused or reset new
    connection, which is what a stopped server looks like.
    """
    return isinstance(error, OperationFailure) and error.has_error_label("SystemOverloadedError")


def rate_limited(error: OperationFailure) -> bool:
    """Whether the embedding service refused a question to an automated index because of its rate limit."""
    return "rate limit exceeded" in str(error).lower() and not overloaded(error)


def unit(vector: list[float]) -> list[float]:
    """The vector at length 1, which `dotProduct` needs at index time and at query time.

    A vector of zeros has no direction and stays as it is: it is as close to one text as to any other.
    """
    length = math.hypot(*vector)
    return [x / length for x in vector] if length else vector


class Store:
    def __init__(self, settings: Settings, model: str | None = None, dimensions: int = 0):
        """`model` names the client-side embedder. Without one, MongoDB creates the embeddings."""
        self.settings = settings
        self.dimensions = dimensions
        self.client: AsyncMongoClient = AsyncMongoClient(
            settings.mongodb_uri.get_secret_value(),
            appname="hybridrag",
            tz_aware=True,
            serverSelectionTimeoutMS=10_000,
        )
        self.db = self.client[settings.mongodb_database]
        self.documents = self.db["documents"]
        self.chunks = self.db["chunks"]
        self.relations = self.db["relations"]
        self.memories = self.db["memories"]
        self.messages = self.db["messages"]
        # Versions removed a moment ago: the search indexes still return their chunks for a while.
        self.removed = self.db["removed"]
        self.auto = model is None
        # Each model has its own field and index definition, so vectors of two models are never compared.
        self.embedded_by = "auto" if model is None else re.sub(r"\W", "_", f"{model}_{dimensions}")
        self.vector_path = f"vectors.{self.embedded_by}"
        self.vector_index = f"chunks_vector_{settings.embedding}"
        self.memory_index = f"memories_vector_{settings.embedding}"
        self._ready: dict[str, float] = {}

    def vector_query(self, text: str, vector: list[float] | None) -> dict[str, Any]:
        """The part of $vectorSearch that differs between automated and client embeddings."""
        if self.auto:
            return {"path": "text", "query": {"text": text}}
        scaled = None if vector is None else unit(vector)
        return {"path": self.vector_path, "queryVector": scaled}

    def pauses(self) -> Iterator[float]:
        """How long to wait before each question to a vector index, without end."""
        pauses = PAUSES_AUTO if self.auto else PAUSES
        yield from pauses
        while True:
            yield pauses[-1]

    def _definitions(self) -> list[tuple[Any, str, str, dict[str, Any]]]:
        embedded: dict[str, Any] = (
            {
                "type": "autoEmbed",
                "modality": "text",
                "path": "text",
                "model": self.settings.model,
                "quantization": "scalar",
            }
            if self.auto
            else {
                "type": "vector",
                "path": self.vector_path,
                "numDimensions": self.dimensions,
                "similarity": "dotProduct",
                "quantization": "scalar",
            }
        )
        fields = self.settings.filterable
        filters = [
            {"type": "filter", "path": p}
            for p in ("workspace", "ingest_id", *(f"metadata.{f}" for f in fields))
        ]
        any_type = [{"type": t} for t in ("token", "number", "date", "boolean")]
        text = {
            "mappings": {
                "dynamic": False,
                "fields": {
                    "text": {"type": "string", "analyzer": self.settings.text_analyzer},
                    "workspace": {"type": "token"},
                    "ingest_id": {"type": "token"},
                    "metadata": {
                        "type": "document",
                        "dynamic": False,
                        "fields": dict.fromkeys(fields, any_type),
                    },
                },
            }
        }
        memory = [{"type": "filter", "path": p} for p in ("id", "workspace", "scope", "user")]
        return [
            (self.chunks, self.vector_index, "vectorSearch", {"fields": [embedded, *filters]}),
            (self.chunks, TEXT_INDEX, "search", text),
            (self.memories, self.memory_index, "vectorSearch", {"fields": [embedded, *memory]}),
        ]

    async def ensure_indexes(self, timeout: float = 300) -> None:
        """Create or update every index and wait until all of them can be queried. Safe to repeat."""
        names = await self.db.list_collection_names()
        if any(
            n.endswith(("text_chunks", "full_docs", "doc_status")) or n == "ingested_chunks"
            for n in names
        ):
            raise ConfigError(
                f"database '{self.db.name}' holds data from hybridrag 0.x. Set MONGODB_DATABASE to a new name and ingest again."
            )
        for name in {"documents", "chunks", "relations", "memories", "messages", "removed"} - set(
            names
        ):
            with contextlib.suppress(CollectionInvalid):  # another process may create it first
                await self.db.create_collection(name)
        await self.documents.create_index([("workspace", ASCENDING), ("source", ASCENDING)])
        await self.documents.create_index(
            "workspace", name="unfinished", partialFilterExpression={"open": True}
        )
        await self.documents.create_index("current_ingest_id")
        await self.chunks.create_index([("workspace", ASCENDING), ("ingest_id", ASCENDING)])
        await self.chunks.create_index("ingest_id")
        await self.relations.create_index([("workspace", ASCENDING), ("keys", ASCENDING)])
        await self.relations.create_index("chunk_id")
        await self.relations.create_index("ingest_id")
        await self.removed.create_index("workspace")
        await self.removed.create_index("at", expireAfterSeconds=120)
        await self.messages.create_index(
            [
                ("workspace", ASCENDING),
                ("scope", ASCENDING),
                ("session", ASCENDING),
                ("at", ASCENDING),
            ]
        )
        seconds = (self.settings.message_ttl_days or 0) * 86400
        ttl = (await self.messages.index_information()).get("ttl")
        if ttl and ttl["expireAfterSeconds"] != seconds:
            await self.messages.drop_index("ttl")
        if seconds:
            await self.messages.create_index("at", expireAfterSeconds=seconds, name="ttl")

        applied = await self._applied()
        wanted = self._definitions()
        states = await self.index_states()
        for collection, name, kind, definition in wanted:
            digest = self._digest(definition)
            existing = {i["name"] async for i in await self._list(collection)}
            for old in existing - {n for c, n, _, _ in wanted if c is collection}:
                if old.startswith(("chunks_vector_", "memories_vector_")):
                    await collection.drop_search_index(old)
            if states[name]["status"] == "FAILED":
                await collection.drop_search_index(name)
                while name in {i["name"] async for i in await self._list(collection)}:
                    await asyncio.sleep(0.5)
                existing.remove(name)
            if name not in existing:
                await collection.create_search_index(
                    SearchIndexModel(name=name, type=kind, definition=definition)
                )
            elif applied.get(name) != digest:
                await collection.update_search_index(name, definition)
            await self.db["hybridrag_meta"].update_one(
                {"_id": "indexes_applied"},
                {"$set": {f"indexes.{name}": digest}},
                upsert=True,
            )
        deadline = time.monotonic() + timeout
        while True:
            states = await self.index_states()
            if failed := [n for n, s in states.items() if s["status"] == "FAILED"]:
                raise NotReadyError(self._explain({n: states[n] for n in failed}))
            if all(s["queryable"] and s["status"] == "READY" for s in states.values()):
                return
            if time.monotonic() > deadline:
                raise NotReadyError(
                    f"still not ready after {timeout:.0f}s. {self._explain(states)}"
                )
            await asyncio.sleep(1)

    @staticmethod
    def _digest(definition: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()

    async def _applied(self) -> dict[str, str]:
        return (await self.db["hybridrag_meta"].find_one({"_id": "indexes_applied"}) or {}).get(
            "indexes", {}
        )

    async def _list(self, collection: Any) -> Any:
        try:
            return await collection.list_search_indexes()
        except OperationFailure as error:
            if error.code not in NO_SEARCH:
                raise
            raise ConfigError(
                "this MongoDB has no Search. Run `hybridrag up` for a local one, or use an Atlas cluster."
            ) from error

    async def index_states(self) -> dict[str, dict[str, Any]]:
        states: dict[str, dict[str, Any]] = {}
        for collection, name, _, _ in self._definitions():
            found = [i async for i in await self._list(collection) if i["name"] == name]
            index = found[0] if found else {}
            states[name] = {
                "status": index.get("status", "MISSING"),
                "queryable": bool(index.get("queryable")),
                "message": index.get("message"),
            }
        return states

    @staticmethod
    def _explain(states: dict[str, dict[str, Any]]) -> str:
        parts = [
            f"{n} is {s['status']}" + (f" ({s['message']})" if s["message"] else "")
            for n, s in states.items()
        ]
        hint = (
            "Run `hybridrag setup`."
            if any(s["status"] in ("MISSING", "FAILED") for s in states.values())
            else "They are being built. Try again in a moment."
        )
        return f"Search indexes are not ready: {'; '.join(parts)}. {hint}"

    async def require(self, *names: str, fresh: bool = False) -> None:
        """Raise with the reason when an index a call depends on cannot answer.

        Success is remembered for a minute, because a missing index gives no results instead of an error.
        """
        now = time.monotonic()
        if not fresh and all(
            now - self._ready.get(n, -REMEMBER_READY) < REMEMBER_READY for n in names
        ):
            return
        states = {n: s for n, s in (await self.index_states()).items() if n in names}
        if bad := {n: s for n, s in states.items() if not s["queryable"]}:
            raise NotReadyError(self._explain(bad))
        applied = await self._applied()
        if any(
            applied.get(n) != self._digest(d) for _, n, _, d in self._definitions() if n in names
        ):
            raise NotReadyError(
                "the settings changed since the search indexes were built. Run `hybridrag setup`."
            )
        self._ready.update(dict.fromkeys(names, now))
