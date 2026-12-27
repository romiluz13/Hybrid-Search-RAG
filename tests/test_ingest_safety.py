"""What readers see while an ingest is running, fails, or dies half way."""

import asyncio
import contextlib
import os
import sys
from datetime import UTC, datetime, timedelta

import pytest
from pymongo.errors import AutoReconnect
from scripted import ScriptedLLM

from hybridrag import FilterError
from hybridrag.graph import related_chunks
from hybridrag.ingest import Ingestor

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
    monkeypatch.setattr(rag.store.chunks, "delete_many", dies)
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

    monkeypatch.setattr(rag.store.relations, "insert_many", down)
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


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS refuses a file name that is not UTF-8")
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


def pause(monkeypatch, target, name):
    """Stop one database call until `go` is set, as if this process were suspended there."""
    real, reached, go = getattr(target, name), asyncio.Event(), asyncio.Event()

    async def wait(*args, **kwargs):
        if not reached.is_set():
            reached.set()
            await go.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(target, name, wait)
    return reached, go


async def healthy(rag, *expected):
    """What the documents say and what a search finds agree, and nothing is left behind."""
    documents = {d.source: d.chunks for d in await rag.documents()}
    stored = await rag.store.chunks.count_documents({"workspace": rag.workspace})
    assert stored == sum(documents.values())
    found = await texts(rag, "hinge brass costs coins")
    assert all(word in found for word in expected), found
    assert await rag.repair() == 0


async def test_a_run_that_wakes_after_repair_finished_its_work_destroys_nothing(rag, monkeypatch):
    reached, go = pause(monkeypatch, Ingestor, "_switch")
    slow = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    await reached.wait()
    await expire_leases(rag)
    assert await rag.repair() == 1
    go.set()
    assert (await slow).status == "ready"
    await healthy(rag, "brass", "seven")


async def test_a_run_that_wakes_after_another_took_over_destroys_nothing(rag, monkeypatch):
    reached, go = pause(monkeypatch, Ingestor, "_switch")
    slow = asyncio.create_task(rag.ingest_text(OLD, source="g"))
    await reached.wait()
    await expire_leases(rag)
    assert (await rag.ingest_text(NEW, source="g")).status == "ready"
    go.set()
    assert (await slow).status == "busy"
    await healthy(rag, "brass", "seven")


async def test_a_delete_does_not_touch_an_ingest_that_starts_meanwhile(rag, monkeypatch):
    await rag.ingest_text(OLD, source="g")
    reached, go = pause(monkeypatch, rag.store.chunks, "delete_many")
    delete = asyncio.create_task(rag.delete("g"))
    await reached.wait()
    ingest = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    await asyncio.sleep(1)
    go.set()
    assert await delete
    assert (await ingest).status == "ready"
    await healthy(rag, "brass", "seven")


async def test_a_delete_during_an_ingest_wins_and_leaves_nothing(rag, monkeypatch):
    reached, go = pause(monkeypatch, Ingestor, "_switch")
    ingest = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    await reached.wait()
    assert await rag.delete("g")
    go.set()
    assert (await ingest).status == "busy"
    await healthy(rag)
    assert await rag.documents() == []


async def test_an_unfinished_version_from_another_model_does_not_stop_repair(rag, monkeypatch):
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 0)
    assert (await rag.ingest_text(NEW, source="g")).status == "indexing"
    monkeypatch.undo()
    await rag.store.documents.update_many(
        {"workspace": rag.workspace}, {"$set": {"pending.embedded_by": "another_model"}}
    )
    assert await rag.repair() == 1
    await healthy(rag)


async def test_the_lease_survives_a_lost_connection(rag, monkeypatch):
    monkeypatch.setattr("hybridrag.ingest.LEASE_SECONDS", 1.5)
    real, failures = rag.store.documents.update_many, []

    async def flaky(*args, **kwargs):
        if not failures:
            failures.append(1)
            raise AutoReconnect("connection lost")
        return await real(*args, **kwargs)

    monkeypatch.setattr(rag.store.documents, "update_many", flaky)
    reached, go = pause(monkeypatch, Ingestor, "_switch")
    slow = asyncio.create_task(rag.ingest_text(NEW, source="g"))
    await reached.wait()
    await asyncio.sleep(3)
    assert failures and (await rag.ingest_text(OLD, source="g")).status == "busy"
    go.set()
    assert (await slow).status == "ready"


async def test_a_search_never_mixes_two_versions(rag):
    def version(n):
        return "\n\n".join(f"# Part {i}\n\nZephyr version{n} part {i}." for i in range(150))

    await rag.ingest_text(version(0), source="g")
    seen, done = [], asyncio.Event()

    async def read():
        while not done.is_set():
            hits = await rag.search("zephyr", mode="text", k=200)
            seen.append({word for h in hits for word in h.text.split() if "version" in word})

    readers = [asyncio.create_task(read()) for _ in range(3)]
    for n in (1, 2, 3):
        assert (await rag.ingest_text(version(n), source="g")).status == "ready"
    done.set()
    await asyncio.gather(*readers)
    assert len(seen) > 20 and all(len(versions) == 1 for versions in seen)


async def test_a_date_and_its_text_are_different_metadata(rag):
    day = datetime(2024, 1, 1)
    assert (await rag.ingest_text("x", source="d", metadata={"year": str(day)})).status == "ready"
    assert (await rag.ingest_text("x", source="d", metadata={"year": day})).status == "ready"


async def test_a_run_that_wakes_before_it_drops_a_version_someone_finished_destroys_nothing(
    rag, monkeypatch
):
    await rag.ingest_text(OLD, source="g")
    timeout = rag.store.settings.ready_timeout
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 0)
    assert (await rag.ingest_text(NEW, source="g")).status == "indexing"
    monkeypatch.setattr(rag.store.settings, "ready_timeout", timeout)
    reached, go = pause(monkeypatch, Ingestor, "_drop_pending")
    slow = asyncio.create_task(rag.ingest_text(OLD, source="g"))
    await reached.wait()
    await expire_leases(rag)
    assert await rag.repair() == 1
    go.set()
    assert (await slow).status == "busy"
    await healthy(rag, "brass", "seven")


def pumps(n):
    return "\n\n".join(f"# Part {i}\n\nZephyr pump {i}." for i in range(n))


MANUAL = "The manual mentions a zephyr pump once among many other unrelated words here."


@pytest.mark.parametrize("change", ["replace", "delete"])
async def test_removed_chunks_do_not_push_live_ones_out_of_a_search(rag, change):
    await rag.ingest_text(MANUAL, source="manual")
    await rag.ingest_text(pumps(300), source="large")
    if change == "replace":
        assert (await rag.ingest_text("Nothing to see.", source="large")).status == "ready"
    else:
        assert await rag.delete("large")
    end = asyncio.get_running_loop().time() + 3
    while asyncio.get_running_loop().time() < end:
        for mode in ("vector", "text", "hybrid"):
            hits = await rag.search("zephyr pump", mode=mode)
            assert "manual" in [hit.source for hit in hits], mode


async def test_an_ingest_that_starts_during_a_search_does_not_empty_it(rag, monkeypatch):
    await rag.ingest_text(MANUAL, source="manual")
    written, go = pause(monkeypatch, Ingestor, "_switch")
    real, started = type(rag)._now, []

    async def now(self, filter=None):
        where = await real(self, filter)
        if not started:
            started.append(asyncio.create_task(rag.ingest_text(pumps(300), source="large")))
            await written.wait()
        return where

    monkeypatch.setattr(type(rag), "_now", now)
    assert [hit.source for hit in await rag.search("zephyr pump")] == ["manual"]
    go.set()
    assert (await started[0]).status == "ready"


async def test_a_graph_search_never_shows_two_versions(rag, monkeypatch):
    def version(word):
        return "\n\n".join(f"# Part {i}\n\n{word} fact {i} about Orion." for i in range(8))

    facts = {f"{w} fact": [("Orion", "has", w)] for w in ("Early", "Late")}
    rag = rag.with_llm(ScriptedLLM(relations=facts))
    await rag.ingest_text(version("Early"), source="g", graph=True)
    real, changed = related_chunks, []

    async def related(*args, **kwargs):
        if not changed:
            changed.append((await rag.ingest_text(version("Late"), source="g", graph=True)).status)
        return await real(*args, **kwargs)

    monkeypatch.setattr("hybridrag.graph.related_chunks", related)
    hits = await rag.search("fact about Orion", mode="graph", k=20)
    assert changed == ["ready"]
    assert len(hits) == 8 and len({"Late" in hit.text for hit in hits}) == 1


async def test_a_delete_does_not_follow_a_document_to_another_tenant(rag, monkeypatch):
    await rag.ingest_text(OLD, source="g", metadata={"tenant": "a"})
    reached, go = pause(monkeypatch, rag.store.documents, "find_one_and_update")
    delete = asyncio.create_task(rag.scoped(tenant="a").delete("g"))
    await reached.wait()
    assert (await rag.ingest_text(NEW, source="g", metadata={"tenant": "b"})).status == "ready"
    go.set()
    assert not await delete
    assert [d.source for d in await rag.scoped(tenant="b").documents()] == ["g"]


async def test_a_tenant_view_cannot_repair_what_belongs_to_others(rag):
    with pytest.raises(FilterError, match="whole workspace"):
        await rag.scoped(tenant="a").repair()


@pytest.mark.parametrize("then", ["repair", "ingest"])
@pytest.mark.parametrize("dies_at", [("removed", "insert_one"), ("chunks", "delete_many")])
async def test_an_interrupted_delete_hides_nothing_else_and_can_be_finished(
    rag, monkeypatch, dies_at, then
):
    await rag.ingest_text(MANUAL, source="manual")
    await rag.ingest_text(pumps(100), source="large")

    async def dies(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(getattr(rag.store, dies_at[0]), dies_at[1], dies)
        with pytest.raises(asyncio.CancelledError):
            await rag.delete("large")
    await rag.store.removed.delete_many({"workspace": rag.workspace})  # as if two minutes passed

    for mode in ("vector", "text", "hybrid"):
        assert [h.source for h in await rag.search("zephyr pump", mode=mode)] == ["manual"]
    assert [d.source for d in await rag.documents()] == ["manual"]
    assert not await rag.delete("large")
    if then == "repair":
        assert await rag.repair() == 1
        assert await rag.store.documents.count_documents({"workspace": rag.workspace}) == 1
    else:
        assert (await rag.ingest_text(pumps(100), source="large")).status == "ready"
    await healthy(rag)


async def test_an_ingest_over_an_interrupted_delete_starts_a_new_document(rag, monkeypatch):
    await rag.ingest_text(OLD, source="g", title="Secret plan", metadata={"tenant": "a"})

    async def dies(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(rag.store.chunks, "delete_many", dies)
        with pytest.raises(asyncio.CancelledError):
            await rag.delete("g")
    with monkeypatch.context() as patch:
        patch.setattr(rag.store.settings, "ready_timeout", 0)
        waiting = await rag.ingest_text(NEW, source="g", metadata={"tenant": "b"})
    assert waiting.status == "indexing"
    assert await rag.scoped(tenant="a").documents() == []
    (listed,) = await rag.scoped(tenant="b").documents()
    assert listed.title != "Secret plan"
    assert await rag.scoped(tenant="b").delete("g")
    await healthy(rag)
    assert await rag.documents() == []
