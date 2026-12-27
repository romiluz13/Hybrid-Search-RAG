"""The public class: ingest, search, documents, and scoped views."""

from __future__ import annotations

import asyncio
import dataclasses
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
from .store import TEXT_INDEX, Store, overloaded, rate_limited, unit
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
        # Shared by every scoped view, so a view per request does not open new connections.
        self._clients: dict[str, Any] = {}
        self._llm = llm
        if embedder is None and self.settings.embedding == "client":
            embedder = self.voyage
        self.embedder = embedder
        self.store = (
            Store(
                self.settings,
                getattr(embedder, "name", type(embedder).__name__),
                embedder.dimensions,
            )
            if embedder
            else Store(self.settings)
        )
        self.workspace = self.settings.workspace
        self.scope: dict[str, Any] = {}

    async def __aenter__(self) -> HybridRAG:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        for client in self._clients.values():
            if close := getattr(client, "close", None):
                await close()
        await self.store.client.close()

    @property
    def db(self) -> Any:
        return self.store.db

    @property
    def voyage(self) -> Voyage:
        if "voyage" not in self._clients:
            self._clients["voyage"] = Voyage(self.settings)
        return self._clients["voyage"]

    @property
    def llm(self) -> LLM:
        if self._llm is not None:
            return self._llm
        if "llm" not in self._clients:
            self._clients["llm"] = connect(self.settings)
        return self._clients["llm"]

    def with_llm(self, model: LLM) -> HybridRAG:
        """The same knowledge base, answered by another model."""
        view = self.scoped()
        view._llm = model
        return view

    def scoped(self, workspace: str | None = None, **scope: str | int | bool) -> HybridRAG:
        """A view that can only read and write data with these metadata values, such as `tenant="acme"`.

        The scope is added to every filter and stamped on everything written through the view.
        """
        if workspace == "" or "" in scope.values() or None in scope.values():
            raise FilterError("a scope cannot be empty")
        if not all(isinstance(value, str | int) for value in scope.values()):
            raise FilterError("a scope value must be a text, a whole number or a boolean")
        for name, value in scope.items():
            if name not in self.settings.filterable:
                raise FilterError(
                    f"'{name}' must be listed in FILTER_FIELDS before it can be a scope"
                )
            mine = self.scope.get(name, value)
            if (type(mine), mine) != (type(value), value):
                raise FilterError(f"this view is already limited to {name}={self.scope[name]!r}")
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view.workspace = workspace or self.workspace
        view.scope = {**self.scope, **scope}
        return view

    @property
    def scope_key(self) -> str:
        return json.dumps(self.scope, sort_keys=True) if self.scope else ""

    def _where(self, filter: Mapping[str, Any] | None = None) -> filters.Where:
        fields = self.settings.filterable
        return filters.Where(
            self.workspace,
            filters.normalize(self.scope, fields) + filters.normalize(filter, fields),
        )

    async def _now(self, filter: Mapping[str, Any] | None = None) -> filters.Where:
        """What this view may see at this moment.

        Versions that are being ingested or were just removed are left out inside the search indexes, so
        their chunks cannot take the places of others.
        """
        hidden: list[str] = []
        # In this order: a version is noted as removed before its document stops being open.
        async for d in self.store.documents.find(
            {"workspace": self.workspace, "open": True}, {"stamps": 1, "current_ingest_id": 1}
        ):
            hidden += [stamp for stamp in d["stamps"] if stamp != d.get("current_ingest_id")]
        async for d in self.store.removed.find({"workspace": self.workspace}, {"stamps": 1}):
            hidden += d["stamps"]
        return dataclasses.replace(self._where(filter), hidden=tuple(sorted(set(hidden))))

    async def ensure_indexes(self, timeout: float = 300) -> None:
        """Create the search indexes and wait until they answer. Run once per database, or after settings change."""
        if embedder := self.embedder:
            # Memories have no source to ingest again, so a change of model embeds them here. This comes
            # first, so an index that is reported ready contains them. Each is embedded alone: a context
            # model reads the texts of one call as one document, and these belong to different users.
            async def embed(row: dict[str, Any]) -> None:
                vector = unit((await embedder.embed_chunks([row["text"]]))[0])
                await self.store.memories.update_one(
                    {"_id": row["_id"]}, {"$set": {self.store.vector_path: vector}}
                )

            todo, after = {self.store.vector_path: None}, {}
            while True:
                found = self.store.memories.find(todo | after).sort("_id", 1).limit(8)
                if not (rows := await found.to_list()) and not after:
                    break
                # By `_id`, so that a batch does not read all the memories that are done already. Then once
                # more from the start: ids are random, so one written meanwhile can sort before this batch.
                after = {"_id": {"$gt": rows[-1]["_id"]}} if rows else {}
                # All of them finish before an error is raised, so that what was embedded is kept.
                for outcome in await asyncio.gather(*map(embed, rows), return_exceptions=True):
                    if isinstance(outcome, BaseException):
                        raise outcome
        await self.store.ensure_indexes(timeout)

    # Knowledge base

    async def ingest(
        self,
        path: str | Path,
        *,
        base: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
        graph: bool | None = None,
    ) -> list[IngestResult]:
        """Ingest a file or a folder. A source that was ingested before is replaced.

        A source is named by its path inside `base`, which is the folder itself unless you say otherwise.
        `graph=True` also extracts relations with the configured LLM.
        """
        root = await asyncio.to_thread(Path(path).resolve, True)
        inside_of = root if root.is_dir() else root.parent
        if base is not None:
            inside_of = await asyncio.to_thread(Path(base).resolve, True)
            if not inside_of.is_dir() or not root.is_relative_to(inside_of):
                raise ValueError(f"{path} must be inside the base folder {base}")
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
                and not any(part.startswith(".") for part in p.relative_to(root).parts)
            )
        ]
        results: list[IngestResult] = []
        items: list[Item] = []
        for file in files:
            source = file.relative_to(inside_of).as_posix()
            try:
                source.encode()
                items.append(
                    self._item(await asyncio.to_thread(parse.read, file), source, metadata)
                )
            except FilterError:
                raise
            except Exception as error:
                shown = source.encode("utf-8", "backslashreplace").decode()
                results.append(IngestResult(source=shown, status="failed", error=str(error)[:500]))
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
            given = values.setdefault(name, value)
            if (type(given), given) != (type(value), value):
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
            return await self._ingestor().run(items, extract)

    def _listed(self) -> dict[str, Any]:
        return {**self._where().mql(), "status": {"$ne": "deleting"}}

    async def documents(self, limit: int = 1000) -> list[Document]:
        cursor = self.store.documents.find(self._listed()).sort("source", 1).limit(limit)
        found = []
        async for d in cursor:
            if not self.store.auto and d.get("embedded_by") not in (None, self.store.embedded_by):
                d["status"] = "outdated"
            found.append(Document.model_validate({**d, "id": d["_id"]}))
        return found

    async def delete(self, source: str | None = None, *, id: str | None = None) -> bool:
        """Delete a document and everything derived from it. Returns whether it existed.

        Tenants can use the same source name. If a name fits several documents, pass the `id` instead.
        """
        if (source is None) == (id is None):
            raise ValueError("name a source or an id")
        match = {"source": source} if id is None else {"_id": id}
        while found := await self.store.documents.find({**match, **self._listed()}).to_list():
            if len(found) > 1:
                raise ValueError(
                    f"{len(found)} documents are named {source}. Delete by id, or through a scoped view"
                )
            doc = found[0]
            if any(doc["metadata"].get(name) != value for name, value in self.scope.items()):
                raise FilterError("this document is shared with other scopes")
            # If its metadata changed since it was read, it may belong to someone else now, so look again.
            if await self._ingestor().delete(doc):
                return True
        return False

    def _ingestor(self) -> Ingestor:
        return Ingestor(self.store, self.embedder, self.workspace, self.scope_key)

    async def repair(self) -> int:
        """Clean up after ingests that were interrupted. Returns how many documents were affected."""
        if self.scope:
            raise FilterError("repair works on a whole workspace, not on a scoped view")
        return await self._ingestor().repair()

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
        weight = self.settings.vector_weight if vector_weight is None else vector_weight
        if not 0 <= weight <= 1:
            raise ValueError("vector_weight must be between 0 and 1")
        rerank = rerank or self.settings.rerank
        if rerank not in ("off", "api", "native"):
            raise ValueError("rerank must be off, api or native")
        if mode == "graph" and rerank == "native":
            raise ValueError('native reranking cannot cover graph results. Use rerank="api"')
        self._where(filter)  # a wrong filter fails before anything is asked
        base: Mode = "hybrid" if mode == "graph" else mode
        depth = min(max(candidates, k * 2), 1000)
        with tracer.start_as_current_span(
            "hybridrag.search", attributes={"hybridrag.mode": mode, "hybridrag.k": k}
        ) as span:
            vector = None
            if self.embedder and mode != "text":
                vector = await self.embedder.embed_query(query)
            for _ in range(5):
                where = await self._now(filter)
                pipeline = self._pipeline(query, vector, base, where, fusion, weight, depth)
                if rerank == "native":
                    pipeline += search.native_rerank(query, self.settings.rerank_model, depth)
                found = await self._aggregate(pipeline, base)
                rows = [row for row in found if row["current"]]
                short = len(rows) < len(found)
                places = search.ranks(rows, base)
                for place, row in enumerate(rows, 1):
                    row["ranks"] = {"rerank": place} if rerank == "native" else places[place - 1]
                if mode == "graph" and rows:
                    seeds = [row["_id"] for row in rows[:5]]
                    rows = graph.fuse(rows, await graph.related_chunks(self.store, where, seeds))
                version: dict[str, str] = {}
                for row in rows:
                    version.setdefault(row["document_id"], row["ingest_id"])
                whole = [row for row in rows if version[row["document_id"]] == row["ingest_id"]]
                short = short or len(whole) < max(k, len(rows))
                rows = whole
                if not await self._disturbed(where, short):
                    break
            if not rows:
                await self._explain_nothing(base)
            if rerank == "api" and rows:
                order = await self.voyage.rerank(query, [r["text"] for r in rows])
                rows = [rows[i] | {"score": score} for i, score in order]
            span.set_attribute("hybridrag.results", min(k, len(rows)))
        return [self._hit(row) for row in rows[:k]]

    async def _disturbed(self, where: filters.Where, short: bool) -> bool:
        """Whether an ingest or delete that ran during a search can have cost it results."""
        if where.hidden and await self.store.documents.find_one(
            {"current_ingest_id": {"$in": where.hidden}}, {"_id": 1}
        ):
            return True
        return short and (await self._now()).hidden != where.hidden

    def _pipeline(
        self,
        query: str,
        vector: list[float] | None,
        mode: Mode,
        where: filters.Where,
        fusion: Fusion,
        weight: float,
        depth: int,
    ) -> list[dict[str, Any]]:
        by_vector = search.vector_stage(self.store, query, vector, where, depth)
        by_text = search.text_stages(query, where, depth)
        if mode == "vector":
            found = [by_vector, {"$addFields": {"score": {"$meta": "vectorSearchScore"}}}]
        elif mode == "text":
            found = [*by_text, {"$addFields": {"score": {"$meta": "searchScore"}}}]
        elif mode == "hybrid":
            found = search.fuse(by_vector, by_text, fusion, weight, depth)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return found + search.visible(where, mark=True)

    def _needs(self, mode: Mode) -> list[str]:
        indexes = {"vector": [self.store.vector_index], "text": [TEXT_INDEX]}
        return indexes.get(mode) or [self.store.vector_index, TEXT_INDEX]

    async def _aggregate(self, pipeline: list[dict[str, Any]], mode: Mode) -> list[dict[str, Any]]:
        await self.store.require(*self._needs(mode))
        try:
            return [row async for row in await self.store.chunks.aggregate(pipeline)]
        except OperationFailure as error:
            message = str(error)
            if "needs to be indexed as" in message:
                raise NotReadyError(
                    "the search indexes do not cover this filter yet. Run `hybridrag setup`."
                ) from error
            if "'$rerank'" in message:
                raise ConfigError(
                    'native reranking needs an Atlas cluster on MongoDB 9.0 or later, with Native Reranking switched on in the project settings. Use rerank="api" elsewhere.'
                ) from error
            if error.code == 40324:  # unrecognized pipeline stage
                raise ConfigError(
                    f"this MongoDB is too old for {mode} search: {message[:120]}. Upgrade it, or use another mode."
                ) from error
            raise

    async def _explain_nothing(self, mode: Mode) -> None:
        """No results is an answer only if the indexes are there and hold the vectors of this model."""
        await self.store.require(*self._needs(mode), fresh=True)
        if mode == "vector" and not self.store.auto:
            other = {"$nin": [None, self.store.embedded_by]}
            if await self.store.documents.find_one({**self._where().mql(), "embedded_by": other}):
                raise NotReadyError(
                    "documents were embedded by another model. ingest them again, or search with mode=text"
                )

    @staticmethod
    def _hit(row: dict[str, Any]) -> Hit:
        return Hit.model_validate({**row, "chunk_id": row["_id"]})

    async def read(self, chunk_id: str, around: int = 1) -> list[Hit]:
        """A chunk with the chunks just before and after it. Empty if this view may not see it."""
        see = search.visible(await self._now())
        found = [
            r
            async for r in await self.store.chunks.aggregate([{"$match": {"_id": chunk_id}}, *see])
        ]
        if not found:
            return []
        near = {"$gte": found[0]["position"] - around, "$lte": found[0]["position"] + around}
        match = {"$match": {"ingest_id": found[0]["ingest_id"], "position": near}}
        rows = await self.store.chunks.aggregate([match, *see, {"$sort": {"position": 1}}])
        return [self._hit(row) async for row in rows]

    async def neighbors(self, name: str, *, depth: int = 1, limit: int = 50) -> list[Neighbor]:
        """Relations around a name, from documents ingested with `graph=True`."""
        if not 1 <= depth <= 3 or not 1 <= limit <= 1000:
            raise ValueError("depth must be 1 to 3 and limit 1 to 1000")
        rows = await graph.neighbors(self.store, await self._now(), name, depth, limit)
        return [Neighbor.model_validate(row) for row in rows]

    # Answers

    def stream(
        self, question: str, *, session: str | None = None, user: str | None = None, **search: Any
    ) -> AsyncIterator[str | Answer]:
        """Text as it is written, then one `Answer` with the checked citations. `search` takes the options of `search()`."""
        return self._traced(answer.stream(self, question, session, user, search))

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
        return self._traced(answer.agent(self, question, session, user, max_steps))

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
    async def _traced(events: AsyncIterator[str | Answer]) -> AsyncIterator[str | Answer]:
        span = tracer.start_span("hybridrag.answer")
        try:
            async for event in events:
                if isinstance(event, Answer):
                    span.set_attribute("hybridrag.citations", len(event.citations))
                yield event
        finally:
            span.end()

    @staticmethod
    async def _last(events: AsyncIterator[str | Answer]) -> Answer:
        async for event in events:
            if isinstance(event, Answer):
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
        vector = None
        if self.embedder:
            vector = unit((await self.embedder.embed_chunks([text]))[0])
            row["vectors"] = {self.store.embedded_by: vector}
        await self.store.memories.insert_one({"_id": row["id"], **row})
        deadline = time.monotonic() + self.settings.ready_timeout
        for pause in self.store.pauses():
            left = deadline - time.monotonic()
            await asyncio.sleep(max(0, min(pause, left)))
            try:
                if await self._find_memories(text, {"id": row["id"]}, 1, vector):
                    break
            except OperationFailure as error:
                if overloaded(error):
                    # Saying only "overloaded, try again" here would store it twice.
                    raise NotReadyError(
                        "the memory was saved, but the database is too overloaded to confirm that it can be found"
                    ) from error
                if not rate_limited(error):
                    raise
            if pause >= left:
                raise NotReadyError("the memory was saved but is not searchable yet")
        return Memory.model_validate(row)

    async def recall(self, query: str, *, user: str = "default", k: int = 5) -> list[Memory]:
        """The memories of a user that are closest to a query."""
        await self.store.require(self.store.memory_index)
        return await self._find_memories(query, self._owner(user=user), k)

    async def _find_memories(
        self, query: str, where: dict[str, Any], k: int, vector: list[float] | None = None
    ) -> list[Memory]:
        if self.embedder and vector is None:
            vector = await self.embedder.embed_query(query)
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
