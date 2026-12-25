"""The public class: ingest, search, documents, and scoped views."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import trace
from pymongo.errors import OperationFailure

from . import answer, filters, graph, parse, search
from .config import Settings
from .ingest import Ingestor, Item
from .llm import LLM, connect
from .store import TEXT_INDEX, Store
from .types import (
    Answer,
    ConfigError,
    Document,
    FilterError,
    Fusion,
    Hit,
    IngestResult,
    Memory,
    Mode,
    Neighbor,
    NotReadyError,
)
from .voyage import Embedder, Voyage

tracer = trace.get_tracer("hybridrag")


class HybridRAG:
    """Search, knowledge base and memory on one MongoDB database.

    async with HybridRAG() as rag:
        await rag.ensure_indexes()
        await rag.ingest("docs/")
        hits = await rag.search("how do I rotate a key?")
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
    ):
        self.settings = settings or Settings()
        if embedder is not None:
            self.settings = self.settings.model_copy(update={"embedding": "client"})
        self._voyage: Voyage | None = None
        self._llm = llm
        if embedder is None and self.settings.embedding == "client":
            embedder = self.voyage
        self.embedder = embedder
        self.store = Store(self.settings, embedder.dimensions if embedder else 0)
        self.workspace = self.settings.workspace
        self.scope: dict[str, Any] = {}

    async def __aenter__(self) -> HybridRAG:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._voyage:
            await self._voyage.close()
        await self.store.client.close()

    @property
    def db(self) -> Any:
        return self.store.db

    @property
    def voyage(self) -> Voyage:
        if self._voyage is None:
            self._voyage = Voyage(self.settings)
        return self._voyage

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = connect(self.settings)
        return self._llm

    def with_llm(self, model: LLM) -> HybridRAG:
        """The same knowledge base, answered by another model."""
        view = self.scoped()
        view._llm = model
        return view

    def scoped(self, workspace: str | None = None, **scope: str | int | bool) -> HybridRAG:
        """A view that can only read and write data with these metadata values, such as `tenant="acme"`.

        The scope is added to every filter and stamped on everything written through the view.
        """
        for name, value in scope.items():
            if name not in self.settings.filterable:
                raise FilterError(
                    f"'{name}' must be listed in FILTER_FIELDS before it can be a scope"
                )
            if self.scope.get(name, value) != value:
                raise FilterError(f"this view is already limited to {name}={self.scope[name]!r}")
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view.workspace = workspace or self.workspace
        view.scope = {**self.scope, **scope}
        return view

    @property
    def scope_key(self) -> str:
        return json.dumps(self.scope, sort_keys=True) if self.scope else ""

    def _conditions(self, filter: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        fields = self.settings.filterable
        return filters.normalize(self.scope, fields) + filters.normalize(filter, fields)

    async def ensure_indexes(self, timeout: float = 300) -> None:
        """Create the search indexes and wait until they answer. Run once per database, or after settings change."""
        await self.store.ensure_indexes(timeout)

    # Knowledge base

    async def ingest(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
        graph: bool | None = None,
    ) -> list[IngestResult]:
        """Ingest a file or a folder. A source that was ingested before is replaced.

        `graph=True` also extracts relations with the configured LLM.
        """
        root = await asyncio.to_thread(Path(path).resolve, True)
        base = root if root.is_dir() else root.parent
        found = [root]
        if root.is_dir():
            # A link that leads out of the folder is skipped, so a folder never pulls in files from elsewhere.
            inside = (
                p for p in root.rglob("*") if p.is_file() and p.resolve().is_relative_to(root)
            )
            found = sorted(inside)
        supported = parse.SUPPORTED | parse.OFFICE
        files = [
            p
            for p in found
            if p == root
            or (
                p.suffix.lower() in supported
                and not any(part.startswith(".") for part in p.relative_to(base).parts)
            )
        ]
        results: list[IngestResult] = []
        items: list[Item] = []
        for file in files:
            source = file.relative_to(base).as_posix()
            try:
                items.append(
                    self._item(await asyncio.to_thread(parse.read, file), source, metadata)
                )
            except FilterError:
                raise
            except Exception as error:
                results.append(IngestResult(source=source, status="failed", error=str(error)[:500]))
        return results + await self._ingest(items, graph)

    async def ingest_text(
        self,
        text: str,
        *,
        source: str,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        graph: bool | None = None,
    ) -> IngestResult:
        """Ingest text you already have. `source` names it: the same name replaces it."""
        return (await self._ingest([self._item(text, source, metadata, title)], graph))[0]

    def _item(
        self, text: str, source: str, metadata: Mapping[str, Any] | None, title: str | None = None
    ) -> Item:
        values = filters.check_metadata(metadata or {})
        for name, value in self.scope.items():
            if values.setdefault(name, value) != value:
                raise FilterError(f"this view can only write {name}={value!r}")
        return Item(source=source, text=text, metadata=values, title=title)

    async def _ingest(self, items: list[Item], use_graph: bool | None) -> list[IngestResult]:
        extract = (
            graph.extractor(self.llm)
            if (self.settings.graph if use_graph is None else use_graph)
            else None
        )
        with tracer.start_as_current_span(
            "hybridrag.ingest", attributes={"hybridrag.documents": len(items)}
        ):
            return await Ingestor(self.store, self.embedder, self.workspace, self.scope_key).run(
                items, extract
            )

    def _documents_filter(self, **more: Any) -> dict[str, Any]:
        return {
            "$and": [{"workspace": self.workspace, **more}, *filters.to_mql(self._conditions())]
        }

    async def documents(self, limit: int = 1000) -> list[Document]:
        cursor = self.store.documents.find(self._documents_filter()).sort("source", 1).limit(limit)
        return [Document.model_validate(d) async for d in cursor]

    async def delete(self, source: str) -> bool:
        """Delete a source and everything derived from it. Returns whether it existed."""
        ids = [
            d["_id"]
            async for d in self.store.documents.find(
                self._documents_filter(source=source), {"_id": 1}
            )
        ]
        # The document goes first: from that moment its chunks are invisible to every search.
        await self.store.documents.delete_many({"_id": {"$in": ids}})
        await self.store.chunks.delete_many({"document_id": {"$in": ids}})
        await self.store.relations.delete_many({"document_id": {"$in": ids}})
        return bool(ids)

    async def repair(self) -> int:
        """Clean up after ingests that were interrupted. Returns how many documents were affected."""
        return await Ingestor(self.store, self.embedder, self.workspace, self.scope_key).repair()

    # Search

    async def search(
        self,
        query: str,
        *,
        k: int = 8,
        mode: Mode = "hybrid",
        filter: Mapping[str, Any] | None = None,
        fusion: Fusion = "rank",
        vector_weight: float | None = None,
        rerank: str | None = None,
        candidates: int = 50,
    ) -> list[Hit]:
        """Find the passages that best answer a query."""
        if not query.strip():
            raise ValueError("the query is empty")
        if not 1 <= k <= 200:
            raise ValueError("k must be between 1 and 200")
        rerank = rerank or self.settings.rerank
        if rerank not in ("off", "api", "native"):
            raise ValueError("rerank must be off, api or native")
        conditions = self._conditions(filter)
        depth = min(max(candidates, k * 2), 1000)
        with tracer.start_as_current_span(
            "hybridrag.search", attributes={"hybridrag.mode": mode, "hybridrag.k": k}
        ) as span:
            base: Mode = "hybrid" if mode == "graph" else mode
            rows = await self._candidates(
                query, base, conditions, fusion, vector_weight, depth, native=rerank == "native"
            )
            if mode == "graph" and rows:
                seeds = [row["_id"] for row in rows[:5]]
                rows = graph.fuse(
                    rows, await graph.related_chunks(self.store, self.workspace, conditions, seeds)
                )
            if rerank == "api" and rows:
                order = await self.voyage.rerank(query, [r["text"] for r in rows])
                rows = [rows[i] | {"score": score} for i, score in order]
            span.set_attribute("hybridrag.results", min(k, len(rows)))
        return [self._hit(row) for row in rows[:k]]

    async def _candidates(
        self,
        query: str,
        mode: Mode,
        conditions: list[dict[str, Any]],
        fusion: Fusion,
        weight: float | None,
        depth: int,
        native: bool,
    ) -> list[dict[str, Any]]:
        s, needed = self.store, set()
        weight = self.settings.vector_weight if weight is None else weight
        text = search.text_stages(query, self.workspace, conditions, depth)
        if mode != "text":
            needed.add(s.vector_index)
            embedded = await self.embedder.embed_query(query) if self.embedder else None
            vector = search.vector_stage(s, query, embedded, self.workspace, conditions, depth)
        if mode != "vector":
            needed.add(TEXT_INDEX)
        if mode == "vector":
            pipeline = [vector, {"$addFields": {"score": {"$meta": "vectorSearchScore"}}}]
        elif mode == "text":
            pipeline = [*text, {"$addFields": {"score": {"$meta": "searchScore"}}}]
        elif mode == "hybrid":
            pipeline = search.fuse(vector, text, fusion, weight, depth)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        pipeline += search.visible(self.workspace, conditions)
        if native:
            pipeline += search.native_rerank(query, self.settings.rerank_model, depth)
        await s.require(*needed)
        try:
            rows = [row async for row in await s.chunks.aggregate(pipeline)]
        except OperationFailure as error:
            message = str(error)
            if "needs to be indexed as" in message:
                raise NotReadyError(
                    "the search indexes do not cover this filter yet. Run `hybridrag setup`."
                ) from error
            if "'$rerank'" in message:
                raise ConfigError(
                    'native reranking needs an Atlas cluster on MongoDB 9.0 or later. Use rerank="api".'
                ) from error
            raise
        for place, row in enumerate(rows, 1):
            details = (row.pop("details", None) or {}).get("details", [])
            row["ranks"] = (
                {
                    d["inputPipelineName"]: d["rank"]
                    for d in details
                    if isinstance(d.get("rank"), int) and d["rank"] > 0
                }
                if mode == "hybrid"
                else {mode: place}
            )
        return rows

    @staticmethod
    def _hit(row: dict[str, Any]) -> Hit:
        return Hit.model_validate({**row, "chunk_id": row["_id"]})

    async def read(self, chunk_id: str, around: int = 1) -> list[Hit]:
        """A chunk with the chunks just before and after it. Empty if this view may not see it."""
        conditions = self._conditions()
        see = search.visible(self.workspace, conditions)
        found = [
            r
            async for r in await self.store.chunks.aggregate([{"$match": {"_id": chunk_id}}, *see])
        ]
        if not found:
            return []
        near = {"$gte": found[0]["position"] - around, "$lte": found[0]["position"] + around}
        match = {"$match": {"document_id": found[0]["document_id"], "position": near}}
        rows = await self.store.chunks.aggregate([match, *see, {"$sort": {"position": 1}}])
        return [self._hit(row) async for row in rows]

    async def neighbors(self, name: str, *, depth: int = 1, limit: int = 50) -> list[Neighbor]:
        """Relations around a name, from documents ingested with `graph=True`."""
        if not 1 <= depth <= 3 or not 1 <= limit <= 1000:
            raise ValueError("depth must be 1 to 3 and limit 1 to 1000")
        rows = await graph.neighbors(
            self.store, self.workspace, self._conditions(), name, depth, limit
        )
        return [Neighbor.model_validate(row) for row in rows]

    # Answers

    def stream(
        self, question: str, *, session: str | None = None, user: str | None = None, **search: Any
    ) -> AsyncIterator[str | Answer]:
        """Text as it is written, then one `Answer` with the checked citations. `search` takes the options of `search()`."""
        return answer.stream(self, question, session, user, search)

    async def ask(
        self, question: str, *, session: str | None = None, user: str | None = None, **search: Any
    ) -> Answer:
        """Answer a question from the knowledge base, with sources."""
        return await self._last(self.stream(question, session=session, user=user, **search))

    def stream_agent(
        self,
        question: str,
        *,
        session: str | None = None,
        user: str | None = None,
        max_steps: int = 6,
    ) -> AsyncIterator[str | Answer]:
        return answer.agent(self, question, session, user, max_steps)

    async def agent(
        self,
        question: str,
        *,
        session: str | None = None,
        user: str | None = None,
        max_steps: int = 6,
    ) -> Answer:
        """Let the model choose what to search and read. `steps` in the answer shows what it did."""
        return await self._last(
            self.stream_agent(question, session=session, user=user, max_steps=max_steps)
        )

    @staticmethod
    async def _last(events: AsyncIterator[str | Answer]) -> Answer:
        with tracer.start_as_current_span("hybridrag.answer") as span:
            async for event in events:
                if isinstance(event, Answer):
                    span.set_attribute("hybridrag.citations", len(event.citations))
                    return event
        raise RuntimeError("the answer stream ended early")

    # Memory

    def _owner(self, **more: Any) -> dict[str, Any]:
        return {"workspace": self.workspace, "scope": self.scope_key, **more}

    async def remember(self, text: str, *, user: str = "default") -> Memory:
        """Store a fact about a user. It can be recalled as soon as this returns."""
        await self.store.require(self.store.memory_index)
        row: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            **self._owner(user=user),
            "text": text,
            "created_at": datetime.now(UTC),
        }
        if self.embedder:
            row["embedding"] = (await self.embedder.embed_chunks([text]))[0]
        await self.store.memories.insert_one({"_id": row["id"], **row})
        deadline = time.monotonic() + self.settings.ready_timeout
        while not await self._find_memories(text, {"id": row["id"]}, 1):
            if time.monotonic() > deadline:
                raise NotReadyError("the memory was saved but is not searchable yet")
            await asyncio.sleep(0.2)
        return Memory.model_validate(row)

    async def recall(self, query: str, *, user: str = "default", k: int = 5) -> list[Memory]:
        """The memories of a user that are closest to a query."""
        await self.store.require(self.store.memory_index)
        return await self._find_memories(query, self._owner(user=user), k)

    async def _find_memories(self, query: str, where: dict[str, Any], k: int) -> list[Memory]:
        vector = await self.embedder.embed_query(query) if self.embedder else None
        stage = {
            "index": self.store.memory_index,
            **self.store.vector_query(query, vector),
            "limit": k,
            "numCandidates": min(10_000, max(100, k * 20)),
            "filter": {"$and": [{f: {"$eq": v}} for f, v in where.items()]},
        }
        rows = await self.store.memories.aggregate(
            [
                {"$vectorSearch": stage},
                {"$match": where},
                {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
            ]
        )
        return [Memory.model_validate(row) async for row in rows]

    async def forget(self, memory_id: str, *, user: str = "default") -> bool:
        return bool(
            (
                await self.store.memories.delete_one(self._owner(_id=memory_id, user=user))
            ).deleted_count
        )

    async def history(self, session: str, limit: int = 100) -> list[dict[str, Any]]:
        """The last messages of a conversation, oldest first."""
        cursor = self.store.messages.find(
            self._owner(session=session), {"_id": 0, "role": 1, "text": 1, "at": 1}
        )
        return [row async for row in cursor.sort([("at", -1), ("n", -1)]).limit(limit)][::-1]

    async def save_turn(self, session: str, question: str, reply: str) -> None:
        both = (("user", question), ("assistant", reply))
        now = datetime.now(UTC)
        await self.store.messages.insert_many(
            [
                {**self._owner(session=session), "role": role, "text": text, "at": now, "n": n}
                for n, (role, text) in enumerate(both)
            ]
        )
