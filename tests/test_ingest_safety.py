"""What readers see while an ingest is running, fails, or dies half way."""

import asyncio
import contextlib
import os
from datetime import UTC, datetime, timedelta

import pytest
from scripted import ScriptedLLM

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
    found = await texts(rag, "costs coins")
    assert ("five" in found) != ("seven" in found)


async def dies(*_, **__):
    raise asyncio.CancelledError


async def expire_leases(rag):
    past = datetime.now(UTC) - timedelta(seconds=1)
    await rag.store.documents.update_many(
        {"workspace": rag.workspace, "run": {"$exists": True}}, {"$set": {"lease_until": past}}
    )


@pytest.mark.parametrize("recover", ["repair", "ingest"])
async def test_a_process_that_dies_right_after_the_switch_loses_nothing(rag, monkeypatch, recover):
    await rag.ingest_text(OLD, source="g")
    monkeypatch.setattr(rag.store.chunks, "update_many", dies)
    with pytest.raises(asyncio.CancelledError):
        await rag.ingest_text(NEW, source="g")
    monkeypatch.undo()
    await expire_leases(rag)
    if recover == "repair":
        assert await rag.repair() == 1
    assert (await rag.ingest_text(NEW, source="g")).status == "unchanged"
    found = await texts(rag, "hinge brass costs coins")
    assert "brass" in found and "seven" in found and "five" not in found
    assert await rag.store.chunks.count_documents({"workspace": rag.workspace}) == 2
    assert await rag.repair() == 0


async def test_a_failed_move_to_another_tenant_changes_nothing(rag):
    class Broken(ScriptedLLM):
        async def extract(self, system, text, schema):
            raise RuntimeError("model is down")

    await rag.ingest_text(OLD, source="g", metadata={"tenant": "a"})
    moved = await rag.with_llm(Broken()).ingest_text(
        OLD, source="g", metadata={"tenant": "b"}, graph=True
    )
    assert moved.status == "failed"
    assert "brass" in await texts(rag.scoped(tenant="a"), "hinge brass")
    assert await texts(rag.scoped(tenant="b"), "hinge brass") == ""


async def test_relations_that_could_not_be_saved_are_found_after_the_next_ingest(rag, monkeypatch):
    facts = {"Orion depends on Lyra": [("Orion", "depends on", "Lyra")]}
    rag = rag.with_llm(ScriptedLLM(relations=facts))

    async def down(*_, **__):
        raise RuntimeError("connection lost")

    monkeypatch.setattr(rag.store.relations, "bulk_write", down)
    with contextlib.suppress(RuntimeError):
        await rag.ingest_text("Orion depends on Lyra.", source="o", graph=True)
    monkeypatch.undo()
    await expire_leases(rag)
    assert (await rag.ingest_text("Orion depends on Lyra.", source="o", graph=True)).status == (
        "ready"
    )
    assert len(await rag.neighbors("Orion")) == 1


async def test_a_large_unfinished_ingest_hides_nothing_and_repair_completes_it(rag, monkeypatch):
    await rag.ingest_text("Zephyr pump manual.", source="visible")
    large = "\n\n".join(f"# Part {i}\n\nZephyr pump part {i}." for i in range(120))
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 0)
    slow = await rag.ingest_text(large, source="large")
    monkeypatch.undo()
    assert slow.status == "indexing" and slow.searchable < 120
    await asyncio.sleep(3)
    for mode in ("text", "vector", "hybrid"):
        assert {h.source for h in await rag.search("Zephyr pump", mode=mode)} == {"visible"}, mode
    assert await rag.repair() == 1
    assert "large" in {h.source for h in await rag.search("Zephyr pump part 7")}
    assert {d.source: (d.status, d.chunks) for d in await rag.documents()}["large"] == (
        "ready",
        120,
    )


async def test_a_file_that_cannot_be_stored_does_not_stop_the_others(rag, tmp_path):
    (tmp_path / "a.md").write_text("Good one.")
    (tmp_path / os.fsdecode(b"bad\xff.md")).write_text("Odd name.")
    results = await rag.ingest(tmp_path)
    assert sorted(r.status for r in results) == ["failed", "ready"]
    huge = await rag.ingest_text("x", source="n", metadata={"year": 10**30})
    assert huge.status == "failed"
    assert [d.source for d in await rag.documents()] == ["a.md"]


async def test_a_document_with_too_many_chunks_is_refused_with_a_reason(rag):
    result = await rag.ingest_text("\n".join(f"# h{i}\nt" for i in range(10_001)), source="big")
    assert result.status == "failed" and "10001 chunks" in result.error


async def test_an_embedder_never_sees_blank_text(rag, monkeypatch):
    embed = rag.embedder.embed_query

    async def strict(text):
        assert text.strip()
        return await embed(text)

    monkeypatch.setattr(rag.embedder, "embed_query", strict)
    assert (await rag.ingest_text("\n" * 300 + "Hello there.", source="n")).status == "ready"


async def test_repair_removes_what_a_dead_delete_left_behind(rag, monkeypatch):
    facts = {"Orion depends on Lyra": [("Orion", "depends on", "Lyra")]}
    rag = rag.with_llm(ScriptedLLM(relations=facts))
    await rag.ingest_text("Orion depends on Lyra.", source="o", graph=True)
    monkeypatch.setattr(rag.store.relations, "delete_many", dies)
    with pytest.raises(asyncio.CancelledError):
        await rag.delete("o")
    monkeypatch.undo()
    assert await rag.repair() == 1
    assert await rag.store.relations.count_documents({"workspace": rag.workspace}) == 0
