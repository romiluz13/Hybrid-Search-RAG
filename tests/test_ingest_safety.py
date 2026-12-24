"""What readers see while an ingest is running, fails, or dies half way."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

OLD = "# Guide\n\nThe hinge is made of brass.\n\n# Price\n\nIt costs five coins."
NEW = "# Guide\n\nThe hinge is made of brass.\n\n# Price\n\nIt costs seven coins."


async def texts(rag, query):
    return " ".join(hit.text for hit in await rag.search(query))


async def test_readers_always_see_one_complete_version_during_a_reingest(rag):
    await rag.ingest_text(OLD, source="g")
    ingest = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    seen = set()
    while not ingest.done():
        found = await texts(rag, "hinge brass costs coins")
        assert "brass" in found
        seen.add(("five" in found, "seven" in found))
    assert (await ingest).status == "ready"
    assert seen <= {(True, False), (False, True)}
    assert "seven" in await texts(rag, "costs coins")


async def test_an_ingest_that_dies_half_way_leaves_the_old_version_and_can_be_repeated(rag):
    await rag.ingest_text(OLD, source="g")
    ingest = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    while await rag.store.chunks.count_documents({"workspace": rag.workspace}) < 3:
        await asyncio.sleep(0.01)
    ingest.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ingest
    await asyncio.sleep(2)
    found = await texts(rag, "hinge brass costs coins")
    assert "brass" in found and "five" in found and "seven" not in found

    assert (await rag.ingest_text(NEW, source="g")).status == "busy"
    past = datetime.now(UTC) - timedelta(seconds=1)
    await rag.store.documents.update_many(
        {"workspace": rag.workspace}, {"$set": {"lease_until": past}}
    )
    assert (await rag.ingest_text(NEW, source="g")).status == "ready"
    assert await rag.store.chunks.count_documents({"workspace": rag.workspace}) == 2


async def test_a_failing_embedding_service_keeps_the_old_version(rag, monkeypatch):
    await rag.ingest_text(OLD, source="g")

    async def broken(chunks):
        raise RuntimeError("embedding service is down")

    monkeypatch.setattr(rag.embedder, "embed_chunks", broken)
    result = await rag.ingest_text(NEW, source="g")
    assert (result.status, "down" in result.error) == ("failed", True)
    fresh = await rag.ingest_text("brand new", source="n")
    assert fresh.status == "failed"
    monkeypatch.undo()
    assert "five" in await texts(rag, "costs coins")
    assert [d.source for d in await rag.documents()] == ["g"]
    assert (await rag.ingest_text(NEW, source="g")).status == "ready"


async def test_repeated_text_in_one_document_is_kept(rag):
    result = await rag.ingest_text(
        "# A\n\nSame words.\n\n# B\n\nOther.\n\n# A\n\nSame words.", source="r"
    )
    assert result.chunks == 3


async def test_moving_a_document_to_another_tenant_hides_it_at_once(rag):
    await rag.ingest_text("Payroll figures.", source="p", metadata={"tenant": "a"})
    assert await rag.scoped(tenant="a").search("payroll")
    await rag.store.documents.update_many(
        {"workspace": rag.workspace}, {"$set": {"metadata.tenant": "b"}}
    )
    await rag.store.chunks.update_many(
        {"workspace": rag.workspace}, {"$set": {"metadata.tenant": "b"}}
    )
    assert await rag.scoped(tenant="a").search("payroll") == []


async def test_repair_cleans_up_after_a_dead_process(rag):
    await rag.ingest_text(OLD, source="g")
    await rag.ingest_text("Doomed text.", source="orphan")
    ingest = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    while await rag.store.chunks.count_documents({"workspace": rag.workspace}) < 4:
        await asyncio.sleep(0.01)
    ingest.cancel()
    await asyncio.gather(ingest, return_exceptions=True)
    await rag.store.documents.delete_one({"workspace": rag.workspace, "source": "orphan"})
    assert await rag.repair() == 1
    past = datetime.now(UTC) - timedelta(seconds=1)
    await rag.store.documents.update_many(
        {"workspace": rag.workspace}, {"$set": {"lease_until": past}}
    )
    assert await rag.repair() == 1
    assert await rag.repair() == 0
    assert await rag.store.chunks.count_documents({"workspace": rag.workspace}) == 2
    assert "five" in await texts(rag, "costs coins")
