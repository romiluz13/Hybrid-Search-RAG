"""Writing documents so that readers always see one complete version.

Every version has an ingest id and owns all of its chunks and relations: nothing is shared between versions,
and nothing is ever deleted except by the id of a version that can no longer be shown. One ingest goes:

1. claim the document (a lease) and list the new id in `stamps`, before any row carries it
2. embed and extract, then write chunks and relations, then save the finished version as `pending`
3. wait until both search indexes return every chunk
4. switch: `pending` becomes the version that readers see, in one update
5. close: remove the versions that are neither shown nor pending, and give the lease back

A process can die between any two of these. The next ingest or `repair()` reads `stamps` and `pending` and
either completes the version or removes it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import bson
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure, PyMongoError

from .parse import CHUNKER, Chunk, chunk, title_of
from .store import OVERLOADED, TEXT_INDEX, Store, overloaded, rate_limited, unit
from .types import IngestResult
from .voyage import Embedder

BATCH_DOCUMENTS = 200
BATCH_CHARS = 4_000_000
MAX_CHUNKS = 10_000  # the most that one $vectorSearch can return, so the most that can be verified
LEASE_SECONDS = 60

# Takes texts and returns the relations found in each.
Extract = Callable[[list[str]], Awaitable[list[list[dict[str, Any]]]]]


def digest(*parts: object) -> str:
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=lambda v: [type(v).__name__, str(v)]).encode()
    ).hexdigest()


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
            stamp = uuid.uuid4().hex
            async with gate:
                try:
                    return await self._write(run, stamp, item, extract)
                except _Lost as error:
                    failed = IngestResult(source=item.source, status="busy", error=str(error))
                except Exception as error:
                    said = OVERLOADED if overloaded(error) else str(error)[:500]
                    failed = IngestResult(source=item.source, status="failed", error=said)
                with contextlib.suppress(Exception):  # if this fails too, repair() does it later
                    await self._discard(run, self._document_id(item), stamp)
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
                        if not await self._discard(run, w.document_id, w.stamp):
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
                with contextlib.suppress(PyMongoError):  # try again well before the lease ends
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
        self,
        run: str,
        document_id: str,
        stamp: str | None = None,
        insert: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Take the lease, or return None while another live process holds it."""
        free = [{"lease_until": None}, {"lease_until": {"$lt": datetime.now(UTC)}}]
        try:
            return await self.store.documents.find_one_and_update(
                {"_id": document_id, "$or": free},
                {
                    "$set": {"run": run, "lease_until": self._lease(), "open": True},
                    **({"$addToSet": {"stamps": stamp}} if stamp else {}),
                    **({"$setOnInsert": insert} if insert else {}),
                },
                upsert=insert is not None,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            return None

    async def _write(
        self, run: str, stamp: str, item: Item, extract: Extract | None
    ) -> _Written | IngestResult:
        s, settings, document_id = self.store, self.store.settings, self._document_id(item)
        version = {
            "fingerprint": digest(
                CHUNKER,
                item.text,
                item.metadata,
                item.title,
                s.embedded_by,
                settings.chunk_chars,
            ),
            "title": item.title or title_of(item.text),
            "metadata": item.metadata,
            "graph": extract is not None,
            "embedded_by": s.embedded_by,
        }

        def is_this(saved: dict[str, Any]) -> bool:
            same = saved.get("fingerprint") == version["fingerprint"]
            return same and (extract is None or bool(saved.get("graph")))

        def unchanged(doc: dict[str, Any]) -> IngestResult | None:
            if not is_this(doc):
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
        if before and await self._kept(before, version, chunks):
            n = len(chunks)
            return IngestResult(source=item.source, status="unchanged", chunks=n, searchable=n)
        now = datetime.now(UTC)
        new = {
            "workspace": self.workspace,
            "source": item.source,
            "status": "indexing",
            "metadata": item.metadata,
            "chunks": 0,
            "created_at": now,
            "updated_at": now,
        }
        doc = await self._claim(run, document_id, stamp, new)
        if doc is None:
            return IngestResult(
                source=item.source, status="busy", error="another process is ingesting this source"
            )
        if (
            doc["status"] == "deleting"
        ):  # nothing of the deleted document may live on in the new one
            doc = await s.documents.find_one_and_update(
                {"_id": document_id, "run": run},
                {"$set": new, "$unset": {"title": ""}},
                return_document=ReturnDocument.AFTER,
            )
            if doc is None:
                raise _Lost("deleted or taken over meanwhile")
        if same := unchanged(doc):
            await self._close(run, await self._drop_pending(run, doc))
            return same
        if is_this(doc.get("pending") or {}) and (stored := await self._stored(doc)):
            return stored

        texts = [c.text for c in chunks]
        vectors: list[Any] = [None] * len(chunks)
        if self.embedder:
            vectors = [unit(v) for v in await self.embedder.embed_chunks(texts)]
        relations = await self._relations(doc, texts, extract) if extract else {}
        shared = {
            "workspace": self.workspace,
            "document_id": document_id,
            "ingest_id": stamp,
            "metadata": item.metadata,
        }
        ids = [f"{stamp}-{position}" for position in range(len(chunks))]
        await s.chunks.insert_many(
            [
                {
                    "_id": ids[position],
                    **shared,
                    "source": item.source,
                    "position": position,
                    "heading": c.heading,
                    "text": c.text,
                    **({"vectors": {s.embedded_by: vectors[position]}} if self.embedder else {}),
                }
                for position, c in enumerate(chunks)
            ],
            ordered=False,
        )
        rows = [
            {"_id": f"{chunk_id}-{n}", **shared, "chunk_id": chunk_id, **relation}
            for chunk_id, text in zip(ids, texts, strict=True)
            for n, relation in enumerate(relations.get(text, []))
        ]
        if rows:
            await s.relations.insert_many(rows, ordered=False)
        saved = await s.documents.update_one(
            {"_id": document_id, "run": run},
            {"$set": {"pending": {"stamp": stamp, "chunks": len(ids), **version}}},
        )
        if not saved.matched_count:
            raise _Lost("deleted or taken over meanwhile")
        return _Written(document_id, stamp, len(ids), texts[0], vectors[0])

    async def _kept(
        self, doc: dict[str, Any], version: dict[str, Any], chunks: list[Chunk]
    ) -> bool:
        """Keep the version that readers see if the new one would be the same, chunk for chunk.

        That is how most sources look after a release that cuts text differently. Embedding them again
        would cost money and change nothing.
        """

        def rest(
            saved: dict[str, Any],
        ) -> bytes:  # as stored, so True is not 1 and a date is itself
            return bson.encode({k: saved.get(k) for k in ("title", "metadata", "embedded_by")})

        if doc.get("open") or doc["chunks"] != len(chunks) or rest(doc) != rest(version):
            return False
        if version["graph"] and not doc.get("graph"):
            return False
        s, shown = self.store, {"ingest_id": doc["current_ingest_id"]}
        fields = {"heading": 1, "text": 1, s.vector_path: 1}
        stored = [c async for c in s.chunks.find(shown, fields).sort("position", 1)]
        if [Chunk(c["text"], c["heading"]) for c in stored] != chunks:
            return False
        # Before 1.1.1, vectors were stored at the length that the embedder gave them.
        vectors = [c["vectors"][s.embedded_by] for c in stored] if self.embedder else []
        if any(not math.isclose(math.hypot(*v), 1, abs_tol=1e-3) for v in vectors):
            return False
        kept = await s.documents.update_one(
            {"_id": doc["_id"], "current_ingest_id": doc["current_ingest_id"], "open": None},
            {"$set": {"fingerprint": version["fingerprint"]}},
        )
        return bool(kept.matched_count)

    async def _relations(
        self, doc: dict[str, Any], texts: list[str], extract: Extract
    ) -> dict[str, list[dict[str, Any]]]:
        """The relations in each text. Texts that the current version already has are not extracted again."""
        known: dict[str, list[dict[str, Any]]] = {}
        if doc.get("graph"):
            s, current = self.store, {"ingest_id": doc["current_ingest_id"]}
            first: dict[str, str] = {}
            async for c in s.chunks.find(current, {"text": 1}):
                first.setdefault(c["text"], c["_id"])
            known = {text: [] for text in first}
            text_of = {chunk_id: text for text, chunk_id in first.items()}
            fields = {"_id": 0, "chunk_id": 1, "keys": 1, "source": 1, "relation": 1, "target": 1}
            async for r in s.relations.find(current, fields):
                if text := text_of.get(r.pop("chunk_id")):
                    known[text].append(r)
        new = [text for text in dict.fromkeys(texts) if text not in known]
        try:
            found = await extract(new)
        except Exception as error:
            raise RuntimeError(f"graph extraction: {error}") from error
        return known | dict(zip(new, found, strict=True))

    async def _stored(self, doc: dict[str, Any]) -> _Written | None:
        """The pending version, if all of it is there and this model embedded it."""
        s, pending = self.store, doc.get("pending")
        if not pending or pending["embedded_by"] != s.embedded_by:
            return None
        chunks = {"ingest_id": pending["stamp"]}
        probe = await s.chunks.find_one(chunks)
        if probe is None or await s.chunks.count_documents(chunks) != pending["chunks"]:
            return None
        vector = probe.get("vectors", {}).get(s.embedded_by)
        return _Written(doc["_id"], pending["stamp"], pending["chunks"], probe["text"], vector)

    async def _drop_pending(self, run: str, doc: dict[str, Any]) -> dict[str, Any]:
        """Give up the pending version. Only the owner may: another process could have shown it already."""
        ours = await self.store.documents.find_one_and_update(
            {"_id": doc["_id"], "run": run},
            {"$unset": {"pending": ""}},
            return_document=ReturnDocument.AFTER,
        )
        if ours is None:
            raise _Lost("deleted or taken over meanwhile")
        return ours

    async def _searchable(self, written: Iterable[_Written]) -> Counter[str]:
        """Count what both indexes can already find of each version, until it is everything or time is up."""
        deadline = time.monotonic() + self.store.settings.ready_timeout
        groups: list[list[_Written]] = [[]]
        for w in written:
            full = sum(g.chunks for g in groups[-1]) + w.chunks > MAX_CHUNKS
            if full or len(groups[-1]) == BATCH_DOCUMENTS:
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
                            {"ingest_id": {"$in": stamps}},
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
                            {"in": {"path": "ingest_id", "value": stamps}},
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

        # The text index first, because asking it is free.
        delay = 0.2
        while (in_text := await ask(by_text)).total() < total and time.monotonic() < deadline:
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 2)
        in_both: Counter[str] = Counter()
        pauses = s.pauses()
        while in_text and in_both.total() < total:
            pause, left = next(pauses), deadline - time.monotonic()
            await asyncio.sleep(max(0, min(pause, left)))
            try:
                in_both |= in_text & await ask(by_vector)
            except OperationFailure as error:
                if not rate_limited(error):
                    raise
            if pause >= left:
                break
        return in_both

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
        await self.remove([i for i in doc["stamps"] if i not in keep])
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

    async def delete(self, doc: dict[str, Any]) -> bool:
        """Delete a document as it was read. Returns False if its metadata has changed since.

        Nothing of it can be found from the first update on. The document itself goes last, so that a later
        ingest or `repair()` can finish the work if this process dies.
        """
        run = uuid.uuid4().hex
        gone = await self.store.documents.find_one_and_update(
            {"_id": doc["_id"], "metadata": doc["metadata"]},
            {
                "$set": {"run": run, "open": True, "status": "deleting"},
                "$unset": dict.fromkeys(
                    (
                        "lease_until",
                        "current_ingest_id",
                        "pending",
                        "fingerprint",
                        "graph",
                        "embedded_by",
                    ),
                    "",
                ),
            },
            return_document=ReturnDocument.AFTER,
        )
        if gone:
            await self._close(run, gone)
        return bool(gone)

    async def remove(self, stamps: list[str]) -> None:
        """Delete whole versions. Only call this for versions that can never be shown again."""
        if not stamps:
            return
        await self.store.removed.insert_one(
            {"workspace": self.workspace, "stamps": stamps, "at": datetime.now(UTC)}
        )
        await self.store.chunks.delete_many({"ingest_id": {"$in": stamps}})
        await self.store.relations.delete_many({"ingest_id": {"$in": stamps}})

    async def _discard(self, run: str, document_id: str, stamp: str) -> bool:
        """Undo what this run wrote, and return False. Returns True if another process has shown it already."""
        doc = await self.store.documents.find_one({"_id": document_id}) or {}
        if doc.get("current_ingest_id") == stamp:
            return True
        waits = (doc.get("pending") or {}).get("stamp") == stamp
        if doc.get("run") == run:
            with contextlib.suppress(_Lost):
                await self._close(run, await self._drop_pending(run, doc) if waits else doc)
        elif not waits:
            # The lease is gone, so this version can no longer become pending.
            await self.remove([stamp])
        return False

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
            docs, waiting = [], {}
            for i in ids:
                if (doc := await self._claim(run, i)) is None:
                    continue
                if stored := await self._stored(doc):
                    waiting[i] = stored
                elif doc.get("pending"):
                    try:
                        doc = await self._drop_pending(run, doc)
                    except _Lost:
                        continue
                docs.append(doc)
            found = await self._searchable(waiting.values())
            for doc in docs:
                w = waiting.get(doc["_id"])
                if w and found[w.document_id] >= w.chunks:
                    doc = await self._switch(run, w) or doc
                await self._close(run, doc)
                touched.add(doc["_id"])
        return len(touched | await self._sweep())

    async def _sweep(self) -> set[str]:
        """Remove versions that no document lists: left by a process that died after it lost the document."""
        gone: dict[str, str] = {}
        for rows in (self.store.chunks, self.store.relations):
            versions = await rows.aggregate(
                [
                    {"$match": {"workspace": self.workspace}},
                    {"$group": {"_id": "$ingest_id", "document_id": {"$first": "$document_id"}}},
                    {
                        "$lookup": {
                            "from": "documents",
                            "localField": "document_id",
                            "foreignField": "_id",
                            "pipeline": [{"$project": {"stamps": 1}}],
                            "as": "document",
                        }
                    },
                    {
                        "$match": {
                            "$expr": {
                                "$not": [
                                    {
                                        "$in": [
                                            "$_id",
                                            {"$ifNull": [{"$first": "$document.stamps"}, []]},
                                        ]
                                    }
                                ]
                            }
                        }
                    },
                ]
            )
            gone |= {row["_id"]: row["document_id"] async for row in versions}
        await self.remove(list(gone))
        return set(gone.values())
