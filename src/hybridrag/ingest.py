"""Writing documents so that readers always see one complete version.

A run writes its chunks next to the old ones, waits until both search indexes can find them, then
switches the document to the new version in one update. A crash at any point leaves the old version
in place, and the next ingest of that source cleans up.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo import UpdateOne
from pymongo.errors import DuplicateKeyError

from .parse import Chunk, chunk, title_of
from .store import TEXT_INDEX, Store
from .types import IngestResult
from .voyage import Embedder

BATCH_DOCUMENTS = 200
BATCH_CHARS = 4_000_000
LEASE_SECONDS = 60


def digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Item:
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    title: str | None = None


@dataclass
class _Pending:
    item: Item
    document_id: str
    chunk_ids: list[str]
    new: list[tuple[str, Chunk]]
    fingerprint: str


class Ingestor:
    def __init__(self, store: Store, embedder: Embedder | None, workspace: str, scope_key: str):
        self.store, self.embedder, self.workspace, self.scope_key = (
            store,
            embedder,
            workspace,
            scope_key,
        )

    async def run(self, items: list[Item], extract: Any = None) -> list[IngestResult]:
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

    async def _batch(self, items: list[Item], extract: Any) -> list[IngestResult]:
        run = uuid.uuid4().hex
        gate = asyncio.Semaphore(8)
        heartbeat = asyncio.create_task(
            self._keep_lease(run, [self._document_id(item) for item in items])
        )

        async def write(item: Item) -> _Pending | IngestResult:
            async with gate:
                return await self._write(run, item, graph=extract is not None)

        async def finish(p: _Pending) -> IngestResult:
            async with gate:
                total, searchable = len(p.chunk_ids), found[p.document_id]
                if searchable < total:
                    await self.store.documents.update_one(
                        {"_id": p.document_id, "run": run},
                        {"$set": {"status": "indexing"}, "$unset": {"lease_until": ""}},
                    )
                    return IngestResult(
                        source=p.item.source,
                        status="indexing",
                        chunks=total,
                        searchable=searchable,
                        error="not searchable yet; ingest this source again to finish",
                    )
                try:
                    relations = await extract(p.new) if extract else []
                except Exception as error:
                    await self._abandon(run, p.document_id, str(error))
                    return IngestResult(
                        source=p.item.source, status="failed", error=f"graph extraction: {error}"
                    )
                return await self._publish(run, p, relations, graph=extract is not None)

        try:
            written = await asyncio.gather(*(write(item) for item in items))
            pending = [w for w in written if isinstance(w, _Pending)]
            found = await self._wait(run, pending) if pending else Counter()
            done = {
                id(p): r
                for p, r in zip(
                    pending, await asyncio.gather(*(finish(p) for p in pending)), strict=True
                )
            }
        finally:
            heartbeat.cancel()
        return [w if isinstance(w, IngestResult) else done[id(w)] for w in written]

    def _document_id(self, item: Item) -> str:
        return digest(self.workspace, self.scope_key, item.source)

    async def _keep_lease(self, run: str, ids: list[str]) -> None:
        """Hold the lease for as long as this process lives, however slow the models are."""
        while True:
            await asyncio.sleep(LEASE_SECONDS / 3)
            await self.store.documents.update_many(
                {"_id": {"$in": ids}, "run": run}, {"$set": {"lease_until": self._lease()}}
            )

    def _lease(self) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=LEASE_SECONDS)

    async def _write(self, run: str, item: Item, graph: bool) -> _Pending | IngestResult:
        s, settings = self.store, self.store.settings
        document_id = self._document_id(item)
        fingerprint = digest(
            item.text,
            item.metadata,
            item.title,
            settings.embedding,
            settings.model,
            settings.chunk_chars,
        )
        before = await s.documents.find_one({"_id": document_id})
        if (
            before
            and before.get("status") == "ready"
            and before.get("fingerprint") == fingerprint
            and (before.get("graph") or not graph)
        ):
            return IngestResult(
                source=item.source,
                status="unchanged",
                chunks=before["chunks"],
                searchable=before["chunks"],
            )
        chunks = chunk(item.text, settings.chunk_chars)
        if not chunks:
            return IngestResult(source=item.source, status="failed", error="no text found")
        now = datetime.now(UTC)
        try:
            await s.documents.update_one(
                {"_id": document_id, "$or": [{"lease_until": None}, {"lease_until": {"$lt": now}}]},
                {
                    "$set": {"run": run, "lease_until": self._lease()},
                    "$setOnInsert": {
                        "workspace": self.workspace,
                        "source": item.source,
                        "status": "indexing",
                        "metadata": item.metadata,
                        "chunks": 0,
                        "created_at": now,
                        "updated_at": now,
                    },
                },
                upsert=True,
            )
        except DuplicateKeyError:
            return IngestResult(
                source=item.source, status="busy", error="another process is ingesting this source"
            )
        try:
            seen: Counter[str] = Counter()
            ids = []
            for c in chunks:
                ids.append(digest(document_id, c.text, seen[c.text]))
                seen[c.text] += 1
            done = {"graph": True} if graph else {}
            known = {
                d["_id"]
                async for d in s.chunks.find({"document_id": document_id, **done}, {"_id": 1})
            }
            vectors = (
                await self.embedder.embed_chunks([c.text for c in chunks])
                if self.embedder
                else [None] * len(chunks)
            )
            title = item.title or title_of(item.text)
            await s.chunks.bulk_write(
                [
                    UpdateOne(
                        {"_id": chunk_id},
                        {
                            "$set": {
                                "workspace": self.workspace,
                                "document_id": document_id,
                                "source": item.source,
                                "title": title,
                                "heading": c.heading,
                                "position": position,
                                "text": c.text,
                                "metadata": item.metadata,
                                **({"embedding": vector} if vector else {}),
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
            await s.relations.update_many(
                {"document_id": document_id}, {"$set": {"metadata": item.metadata}}
            )
        except Exception as error:
            await self._abandon(run, document_id, str(error))
            return IngestResult(source=item.source, status="failed", error=str(error)[:500])
        new = [(i, c) for i, c in zip(ids, chunks, strict=True) if i not in known]
        return _Pending(item, document_id, ids, new, fingerprint)

    async def _wait(self, run: str, pending: list[_Pending]) -> Counter[str]:
        """Count what each index can already find for this run, until it is everything or time is up."""
        s = self.store
        expected = {p.document_id: len(p.chunk_ids) for p in pending}
        total = min(sum(expected.values()), 10_000)
        probe = pending[0].item.text[:200]
        vector = None if s.auto or self.embedder is None else await self.embedder.embed_query(probe)
        group = {"$group": {"_id": "$document_id", "n": {"$sum": 1}}}
        by_vector = [
            {
                "$vectorSearch": {
                    "index": s.vector_index,
                    **s.vector_query(probe, vector),
                    "exact": True,
                    "limit": total,
                    "filter": {
                        "$and": [
                            {"workspace": {"$eq": self.workspace}},
                            {"ingest_ids": {"$eq": run}},
                        ]
                    },
                }
            },
            group,
        ]
        by_text = [
            {
                "$search": {
                    "index": TEXT_INDEX,
                    "compound": {
                        "filter": [
                            {"equals": {"path": "workspace", "value": self.workspace}},
                            {"equals": {"path": "ingest_ids", "value": run}},
                        ]
                    },
                }
            },
            {"$limit": total},
            group,
        ]

        async def count(pipeline: list[dict[str, Any]]) -> Counter[str]:
            return Counter(
                {row["_id"]: row["n"] async for row in await s.chunks.aggregate(pipeline)}
            )

        deadline, delay = time.monotonic() + s.settings.ready_timeout, 0.2
        while True:
            a, b = await asyncio.gather(count(by_vector), count(by_text))
            if min(a.total(), b.total()) >= total:
                return Counter(expected)
            if time.monotonic() > deadline:
                return Counter({d: min(a[d], b[d]) for d in expected})
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 2)

    async def _publish(
        self, run: str, p: _Pending, relations: list[dict[str, Any]], graph: bool
    ) -> IngestResult:
        s, doc = self.store, {"_id": p.document_id, "run": run}
        switched = await s.documents.update_one(
            doc,
            {
                "$set": {
                    "current_ingest_id": run,
                    "status": "ready",
                    "fingerprint": p.fingerprint,
                    "chunks": len(p.chunk_ids),
                    "title": p.item.title or title_of(p.item.text),
                    "metadata": p.item.metadata,
                    "graph": graph,
                    "updated_at": datetime.now(UTC),
                    "error": None,
                }
            },
        )
        if not switched.matched_count:
            await self._abandon(run, p.document_id, "")
            return IngestResult(
                source=p.item.source,
                status="busy",
                error="deleted or taken over by another process",
            )
        await s.chunks.update_many(
            {"document_id": p.document_id}, {"$pull": {"ingest_ids": {"$ne": run}}}
        )
        await s.chunks.delete_many({"document_id": p.document_id, "ingest_ids": []})
        await s.relations.delete_many(
            {"document_id": p.document_id, "chunk_id": {"$nin": p.chunk_ids}}
        )
        if graph:
            for r in relations:
                r |= {
                    "workspace": self.workspace,
                    "document_id": p.document_id,
                    "metadata": p.item.metadata,
                }
            if relations:
                await s.relations.bulk_write(
                    [UpdateOne({"_id": r.pop("_id")}, {"$set": r}, upsert=True) for r in relations]
                )
            await s.chunks.update_many({"document_id": p.document_id}, {"$set": {"graph": True}})
        await s.documents.update_one(doc, {"$unset": {"run": "", "lease_until": ""}})
        return IngestResult(
            source=p.item.source,
            status="ready",
            chunks=len(p.chunk_ids),
            searchable=len(p.chunk_ids),
        )

    async def _abandon(self, run: str, document_id: str, error: str) -> None:
        """Undo a run: forget its chunks, keep the version readers already had."""
        s = self.store
        await s.chunks.update_many({"document_id": document_id}, {"$pull": {"ingest_ids": run}})
        await s.chunks.delete_many({"document_id": document_id, "ingest_ids": []})
        doc = {"_id": document_id, "run": run}
        await s.documents.delete_one({**doc, "current_ingest_id": None})
        await s.documents.update_one(
            doc, {"$set": {"error": error[:500]}, "$unset": {"run": "", "lease_until": ""}}
        )

    async def repair(self) -> int:
        s, now = self.store, datetime.now(UTC)
        dead = {
            "workspace": self.workspace,
            "run": {"$ne": None},
            "lease_until": {"$not": {"$gte": now}},
        }
        interrupted = [d async for d in s.documents.find(dead, {"run": 1})]
        for d in interrupted:
            await self._abandon(d["run"], d["_id"], "the ingest was interrupted")
        orphans = [
            row["_id"]
            async for row in await s.chunks.aggregate(
                [
                    {"$match": {"workspace": self.workspace}},
                    {"$group": {"_id": "$document_id"}},
                    {
                        "$lookup": {
                            "from": "documents",
                            "localField": "_id",
                            "foreignField": "_id",
                            "as": "document",
                        }
                    },
                    {"$match": {"document": []}},
                ]
            )
        ]
        await s.chunks.delete_many({"document_id": {"$in": orphans}})
        await s.relations.delete_many({"document_id": {"$in": orphans}})
        return len(interrupted) + len(orphans)
