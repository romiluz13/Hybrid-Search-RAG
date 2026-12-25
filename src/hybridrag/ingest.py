"""Writing documents so that readers always see one complete version.

Every ingest has an id, its stamp. A chunk lists the stamps of the versions it belongs to, and its id covers
its text and metadata, so writing a new version never changes what the old one shows. One ingest goes:

1. claim the document (a lease) and note the stamp in `stamps`, before any chunk carries it
2. embed and extract, then write chunks and relations, then save the finished version as `pending`
3. wait until both search indexes return every chunk
4. switch: `pending` becomes the version that readers see, in one update
5. close: remove what no version uses, and give the lease back

A process can die between any two of these. The next ingest or `repair()` reads `stamps` and `pending` and
either completes the version or removes it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo import DeleteOne, ReturnDocument, UpdateOne
from pymongo.errors import DuplicateKeyError

from .parse import Chunk, chunk, title_of
from .store import TEXT_INDEX, Store
from .types import IngestResult
from .voyage import Embedder

BATCH_DOCUMENTS = 200
BATCH_CHARS = 4_000_000
MAX_CHUNKS = 10_000  # the most that one $vectorSearch can return, so the most that can be verified
LEASE_SECONDS = 60

Extract = Callable[[list[tuple[str, Chunk]]], Awaitable[list[dict[str, Any]]]]


def digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Item:
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    title: str | None = None


@dataclass
class _Written:
    """A version that is stored but not yet shown. The probe is one of its chunks."""

    document_id: str
    stamp: str
    chunks: int
    probe: str
    vector: list[float] | None


class _Lost(Exception):
    """The document was deleted or taken over while this process worked on it."""


class Ingestor:
    def __init__(self, store: Store, embedder: Embedder | None, workspace: str, scope_key: str):
        self.store, self.embedder = store, embedder
        self.workspace, self.scope_key = workspace, scope_key

    async def run(self, items: list[Item], extract: Extract | None = None) -> list[IngestResult]:
        await self.store.require(self.store.vector_index, TEXT_INDEX)
        batches: list[list[Item]] = [[]]
        size = 0
        for item in items:
            size += len(item.text)
            if len(batches[-1]) == BATCH_DOCUMENTS or size > BATCH_CHARS:
                batches.append([])
                size = len(item.text)
            batches[-1].append(item)
        # A batch spends most of its time waiting for the search indexes, so several run side by side.
        gate = asyncio.Semaphore(4)

        async def run(batch: list[Item]) -> list[IngestResult]:
            async with gate:
                return await self._batch(batch, extract)

        return [
            r for results in await asyncio.gather(*(run(b) for b in batches if b)) for r in results
        ]

    async def _batch(self, items: list[Item], extract: Extract | None) -> list[IngestResult]:
        run = uuid.uuid4().hex
        gate = asyncio.Semaphore(8)

        async def write(item: Item) -> _Written | IngestResult:
            async with gate:
                try:
                    return await self._write(run, item, extract)
                except _Lost as error:
                    failed = IngestResult(source=item.source, status="busy", error=str(error))
                except Exception as error:
                    failed = IngestResult(
                        source=item.source, status="failed", error=str(error)[:500]
                    )
                with contextlib.suppress(Exception):  # if this fails too, repair() does it later
                    await self._discard(run, self._document_id(item))
                return failed

        async def finish(item: Item, w: _Written | IngestResult) -> IngestResult:
            if isinstance(w, IngestResult):
                return w
            result = IngestResult(
                source=item.source,
                status="ready",
                chunks=w.chunks,
                searchable=min(w.chunks, found[w.document_id]),
            )
            async with gate:
                if result.searchable == w.chunks:
                    doc = await self._switch(run, w)
                    if doc is None:
                        await self._discard(run, w.document_id)
                        result.status, result.error = "busy", "deleted or taken over meanwhile"
                        return result
                else:
                    doc = await self.store.documents.find_one({"_id": w.document_id, "run": run})
                    result.status = "indexing"
                    result.error = "not searchable yet; `hybridrag doctor` completes it later"
                if doc:
                    await self._close(run, doc)
            return result

        async with self._lease_kept(run, [self._document_id(item) for item in items]):
            written = await asyncio.gather(*(write(item) for item in items))
            found = await self._searchable([w for w in written if isinstance(w, _Written)])
            return await asyncio.gather(
                *(finish(i, w) for i, w in zip(items, written, strict=True))
            )

    def _document_id(self, item: Item) -> str:
        return digest(self.workspace, self.scope_key, item.source)

    @contextlib.asynccontextmanager
    async def _lease_kept(self, run: str, ids: list[str]) -> Any:
        """Hold the lease for as long as this process lives, however slow the models are."""

        async def renew() -> None:
            while True:
                await asyncio.sleep(LEASE_SECONDS / 3)
                await self.store.documents.update_many(
                    {"_id": {"$in": ids}, "run": run}, {"$set": {"lease_until": self._lease()}}
                )

        task = asyncio.create_task(renew())
        try:
            yield
        finally:
            task.cancel()

    def _lease(self) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=LEASE_SECONDS)

    async def _claim(
        self, run: str, document_id: str, insert: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Take the lease, or return None while another live process holds it."""
        free = [{"lease_until": None}, {"lease_until": {"$lt": datetime.now(UTC)}}]
        try:
            return await self.store.documents.find_one_and_update(
                {"_id": document_id, "$or": free},
                {
                    "$set": {"run": run, "lease_until": self._lease(), "open": True},
                    "$addToSet": {"stamps": run},
                    **({"$setOnInsert": insert} if insert else {}),
                },
                upsert=insert is not None,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            return None

    async def _write(
        self, run: str, item: Item, extract: Extract | None
    ) -> _Written | IngestResult:
        s, settings, document_id = self.store, self.store.settings, self._document_id(item)
        version = {
            "fingerprint": digest(
                item.text, item.metadata, item.title, s.embedded_by, settings.chunk_chars
            ),
            "title": item.title or title_of(item.text),
            "metadata": item.metadata,
            "graph": extract is not None,
            "embedded_by": s.embedded_by,
        }

        def unchanged(doc: dict[str, Any]) -> IngestResult | None:
            if doc.get("fingerprint") != version["fingerprint"] or (
                extract and not doc.get("graph")
            ):
                return None
            n = doc["chunks"]
            return IngestResult(source=item.source, status="unchanged", chunks=n, searchable=n)

        before = await s.documents.find_one({"_id": document_id})
        if before and not before.get("open") and (same := unchanged(before)):
            return same
        chunks = await asyncio.to_thread(chunk, item.text, settings.chunk_chars)
        if not chunks:
            return IngestResult(source=item.source, status="failed", error="no text found")
        if len(chunks) > MAX_CHUNKS:
            return IngestResult(
                source=item.source,
                status="failed",
                error=f"{len(chunks)} chunks; at most {MAX_CHUNKS} fit in one document. Split it, or raise CHUNK_CHARS",
            )
        now = datetime.now(UTC)
        doc = await self._claim(
            run,
            document_id,
            {
                "workspace": self.workspace,
                "source": item.source,
                "status": "indexing",
                "metadata": item.metadata,
                "chunks": 0,
                "created_at": now,
                "updated_at": now,
            },
        )
        if doc is None:
            return IngestResult(
                source=item.source, status="busy", error="another process is ingesting this source"
            )
        if same := unchanged(doc):
            await s.documents.update_one(
                {"_id": document_id, "run": run}, {"$unset": {"pending": ""}}
            )
            await self._close(run, {**doc, "pending": None})
            return same

        seen: Counter[str] = Counter()
        ids = []
        for c in chunks:
            ids.append(digest(document_id, s.embedded_by, item.metadata, c.text, seen[c.text]))
            seen[c.text] += 1
        vectors: list[Any] = [None] * len(chunks)
        if self.embedder:
            vectors = await self.embedder.embed_chunks([c.text for c in chunks])
        relations: list[dict[str, Any]] = []
        new: list[tuple[str, Chunk]] = []
        if extract:
            read = {"document_id": document_id, "graph": True}
            known = {d["_id"] async for d in s.chunks.find(read, {"_id": 1})}
            new = [(i, c) for i, c in zip(ids, chunks, strict=True) if i not in known]
            try:
                relations = await extract(new)
            except Exception as error:
                raise RuntimeError(f"graph extraction: {error}") from error

        shared = {
            "workspace": self.workspace,
            "document_id": document_id,
            "metadata": item.metadata,
        }
        await s.chunks.bulk_write(
            [
                UpdateOne(
                    {"_id": chunk_id},
                    {
                        "$set": {
                            **shared,
                            "source": item.source,
                            "heading": c.heading,
                            "text": c.text,
                            f"positions.{run}": position,
                            **({s.vector_path: vector} if vector else {}),
                        },
                        "$addToSet": {"ingest_ids": run},
                    },
                    upsert=True,
                )
                for position, (chunk_id, c, vector) in enumerate(
                    zip(ids, chunks, vectors, strict=True)
                )
            ],
            ordered=False,
        )
        if relations:
            await s.relations.bulk_write(
                [
                    UpdateOne({"_id": r["_id"]}, {"$set": {**r, **shared}}, upsert=True)
                    for r in relations
                ],
                ordered=False,
            )
        if new:
            await s.chunks.update_many(
                {"_id": {"$in": [i for i, _ in new]}}, {"$set": {"graph": True}}
            )
        saved = await s.documents.update_one(
            {"_id": document_id, "run": run},
            {"$set": {"pending": {"stamp": run, "chunks": len(ids), **version}}},
        )
        if not saved.matched_count:
            raise _Lost("deleted or taken over meanwhile")
        return _Written(document_id, run, len(ids), chunks[0].text, vectors[0])

    async def _searchable(self, written: Iterable[_Written]) -> Counter[str]:
        """Count what both indexes can already find of each version, until it is everything or time is up."""
        deadline = time.monotonic() + self.store.settings.ready_timeout
        groups: list[list[_Written]] = [[]]
        for w in written:
            if sum(g.chunks for g in groups[-1]) + w.chunks > MAX_CHUNKS:
                groups.append([])
            groups[-1].append(w)
        found: Counter[str] = Counter()
        for group in filter(None, groups):
            found |= await self._poll(group, deadline)
        return found

    async def _poll(self, group: list[_Written], deadline: float) -> Counter[str]:
        s, total = self.store, sum(w.chunks for w in group)
        stamps = sorted({w.stamp for w in group})
        count = {"$group": {"_id": "$document_id", "n": {"$sum": 1}}}
        by_vector = [
            {
                "$vectorSearch": {
                    "index": s.vector_index,
                    **s.vector_query(group[0].probe[:200], group[0].vector),
                    "exact": True,
                    "limit": total,
                    "filter": {
                        "$and": [
                            {"workspace": {"$eq": self.workspace}},
                            {"ingest_ids": {"$in": stamps}},
                        ]
                    },
                }
            },
            count,
        ]
        by_text = [
            {
                "$search": {
                    "index": TEXT_INDEX,
                    "compound": {
                        "filter": [
                            {"equals": {"path": "workspace", "value": self.workspace}},
                            {"in": {"path": "ingest_ids", "value": stamps}},
                        ]
                    },
                }
            },
            {"$limit": total},
            count,
        ]

        async def ask(pipeline: list[dict[str, Any]]) -> Counter[str]:
            rows = await s.chunks.aggregate(pipeline)
            return Counter({row["_id"]: row["n"] async for row in rows})

        delay = 0.2
        while True:
            by_both = (await ask(by_vector)) & (await ask(by_text))
            if by_both.total() >= total or time.monotonic() > deadline:
                return by_both
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 2)

    async def _switch(self, run: str, w: _Written) -> dict[str, Any] | None:
        """Show the new version. Returns the document, or None if it is no longer ours."""
        return await self.store.documents.find_one_and_update(
            {"_id": w.document_id, "run": run, "pending.stamp": w.stamp},
            [
                {
                    "$replaceWith": {
                        "$mergeObjects": [
                            "$$ROOT",
                            "$pending",
                            {
                                "current_ingest_id": "$pending.stamp",
                                "status": "ready",
                                "updated_at": "$$NOW",
                            },
                        ]
                    }
                },
                {"$unset": ["pending", "stamp"]},
            ],
            return_document=ReturnDocument.AFTER,
        )

    async def _close(self, run: str, doc: dict[str, Any]) -> None:
        """Remove what neither the current nor the pending version uses, then give the lease back."""
        waiting = (doc.get("pending") or {}).get("stamp")
        keep = [i for i in (doc.get("current_ingest_id"), waiting) if i]
        await self._remove(doc["_id"], [i for i in doc["stamps"] if i not in keep])
        mine = {"_id": doc["_id"], "run": run}
        if not keep:
            await self.store.documents.delete_one(mine)
            return
        done = {"run": "", "lease_until": "", **({} if waiting else {"open": ""})}
        await self.store.documents.update_one(
            mine,
            {
                "$set": {"stamps": keep, "status": "indexing" if waiting else "ready"},
                "$unset": done,
            },
        )

    async def _remove(self, document_id: str, stamps: list[str]) -> None:
        if not stamps:
            return
        s, of_document = self.store, {"document_id": document_id}
        await s.chunks.update_many(
            {**of_document, "ingest_ids": {"$in": stamps}},
            {
                "$pull": {"ingest_ids": {"$in": stamps}},
                "$unset": {f"positions.{i}": "" for i in stamps},
            },
        )
        await s.chunks.delete_many({**of_document, "ingest_ids": []})
        left = await s.chunks.distinct("_id", of_document)
        await s.relations.delete_many({**of_document, "chunk_id": {"$nin": left}})

    async def _discard(self, run: str, document_id: str) -> None:
        """Undo what this run wrote. Readers keep the version they already had."""
        documents, mine = self.store.documents, {"_id": document_id, "run": run}
        await documents.update_one({**mine, "pending.stamp": run}, {"$unset": {"pending": ""}})
        if doc := await documents.find_one(mine):
            await self._close(run, doc)
        else:
            await self._remove(document_id, [run])

    async def repair(self) -> int:
        """Complete or remove what dead processes left behind. Returns how many documents that touched."""
        s, run, touched = self.store, uuid.uuid4().hex, set()
        abandoned = {
            "workspace": self.workspace,
            "open": True,
            "lease_until": {"$not": {"$gte": datetime.now(UTC)}},
        }
        ids = [d["_id"] async for d in s.documents.find(abandoned, {"_id": 1})]
        async with self._lease_kept(run, ids):
            docs = [doc for i in ids if (doc := await self._claim(run, i))]
            waiting = {}
            for doc in docs:
                if pending := doc.get("pending"):
                    probe = await s.chunks.find_one({"ingest_ids": pending["stamp"]}) or {}
                    waiting[doc["_id"]] = _Written(
                        doc["_id"],
                        pending["stamp"],
                        pending["chunks"],
                        probe.get("text", "-"),
                        probe.get("vectors", {}).get(s.embedded_by),
                    )
            found = await self._searchable(waiting.values())
            for doc in docs:
                w = waiting.get(doc["_id"])
                if w and found[w.document_id] >= w.chunks:
                    doc = await self._switch(run, w) or doc
                await self._close(run, doc)
                touched.add(doc["_id"])
        return len(touched | await self._sweep())

    async def _sweep(self) -> set[str]:
        """Remove chunks that belong to no version, and relations that belong to no chunk."""
        s, mine = self.store, {"$match": {"workspace": self.workspace}}
        strays = await s.chunks.aggregate(
            [
                mine,
                {
                    "$lookup": {
                        "from": "documents",
                        "localField": "document_id",
                        "foreignField": "_id",
                        "pipeline": [{"$project": {"open": 1, "current_ingest_id": 1}}],
                        "as": "document",
                    }
                },
                {"$set": {"document": {"$first": "$document"}}},
                {
                    "$match": {
                        "document.open": {"$ne": True},
                        "$expr": {
                            "$not": [{"$in": ["$document.current_ingest_id", "$ingest_ids"]}]
                        },
                    }
                },
                {"$project": {"document_id": 1, "ingest_ids": 1}},
            ]
        )
        found = [row async for row in strays]
        if found:
            # A run that starts now adds its stamp, and then the chunk no longer matches.
            await s.chunks.bulk_write(
                [DeleteOne({"_id": r["_id"], "ingest_ids": r["ingest_ids"]}) for r in found]
            )
        orphans = await s.relations.aggregate(
            [
                mine,
                {
                    "$lookup": {
                        "from": "chunks",
                        "localField": "chunk_id",
                        "foreignField": "_id",
                        "pipeline": [{"$project": {"_id": 1}}],
                        "as": "chunk",
                    }
                },
                {"$match": {"chunk": []}},
                {"$project": {"document_id": 1}},
            ]
        )
        lost = [row async for row in orphans]
        await s.relations.delete_many({"_id": {"$in": [r["_id"] for r in lost]}})
        return {r["document_id"] for r in found + lost}
