import asyncio

import pytest

from hybridrag import ConfigError, FilterError


async def test_an_ingested_text_can_be_found_with_its_source(rag):
    result = await rag.ingest_text(
        "The Zephyr pump must be primed for 40 seconds.", source="pump.md"
    )
    assert result.status == "ready"
    hits = await rag.search("prime the Zephyr pump")
    assert hits[0].source == "pump.md"
    assert "40 seconds" in hits[0].text


async def test_ingesting_a_changed_source_replaces_it(rag):
    await rag.ingest_text("The limit is ten widgets.", source="limits.md")
    await rag.ingest_text("The limit is ninety widgets.", source="limits.md")
    texts = [hit.text for hit in await rag.search("widgets limit")]
    assert texts == ["The limit is ninety widgets."]
    assert [d.source for d in await rag.documents()] == ["limits.md"]


async def test_ingesting_the_same_content_again_does_nothing(rag):
    await rag.ingest_text("Stable text.", source="a.md")
    assert (await rag.ingest_text("Stable text.", source="a.md")).status == "unchanged"


async def test_a_deleted_document_is_gone_and_can_come_back(rag):
    await rag.ingest_text("Secret recipe for bread.", source="bread.md")
    assert await rag.delete("bread.md") is True
    assert await rag.search("bread recipe") == []
    assert await rag.delete("bread.md") is False
    await rag.ingest_text("Secret recipe for bread.", source="bread.md")
    assert len(await rag.search("bread recipe")) == 1


@pytest.mark.parametrize("mode", ["vector", "text", "hybrid"])
async def test_filters_apply_in_every_mode(rag, mode):
    await rag.ingest_text(
        "Annual report on widgets", source="old", metadata={"year": 2019, "category": "report"}
    )
    await rag.ingest_text(
        "Annual report on widgets again",
        source="new",
        metadata={"year": 2026, "category": "report"},
    )
    await rag.ingest_text(
        "Annual report on widgets memo", source="memo", metadata={"year": 2026, "category": "memo"}
    )

    async def sources(filter):
        return {
            hit.source
            for hit in await rag.search("annual widgets report", mode=mode, filter=filter)
        }

    assert await sources({"year": {"$gte": 2020}}) == {"new", "memo"}
    assert await sources({"year": 2026, "category": "report"}) == {"new"}
    assert await sources({"category": {"$in": ["memo"]}}) == {"memo"}
    assert await sources({"$or": [{"year": 2019}, {"category": "memo"}]}) == {"old", "memo"}
    assert await sources({"category": {"$ne": "report"}}) == {"memo"}


async def test_a_filter_on_an_undeclared_field_is_refused_by_name(rag):
    with pytest.raises(FilterError, match="colour"):
        await rag.search("anything", filter={"colour": "red"})
    with pytest.raises(FilterError, match=r"\$where"):
        await rag.search("anything", filter={"year": {"$where": "1"}})


async def test_workspaces_do_not_see_each_other(rag, base_rag):
    await rag.ingest_text("Only here: marmalade.", source="x")
    assert await base_rag.scoped(workspace="elsewhere").search("marmalade") == []


@pytest.mark.parametrize("mode", ["vector", "text", "hybrid"])
async def test_a_scoped_view_reads_writes_and_deletes_only_its_own(rag, mode):
    a, b = rag.scoped(tenant="a"), rag.scoped(tenant="b")
    await a.ingest_text("Budget is 100 euros.", source="budget.md")
    await b.ingest_text("Budget is 999 euros.", source="budget.md")
    assert [h.text for h in await a.search("budget euros", mode=mode)] == ["Budget is 100 euros."]
    assert [h.text for h in await a.search("budget euros", mode=mode, filter={"tenant": "b"})] == []
    assert await a.delete("budget.md") is True
    assert [h.text for h in await b.search("budget euros", mode=mode)] == ["Budget is 999 euros."]


async def test_a_scoped_view_cannot_write_for_another_scope(rag):
    with pytest.raises(FilterError, match="tenant"):
        await rag.scoped(tenant="a").ingest_text("x", source="x", metadata={"tenant": "b"})


async def test_concurrent_ingests_of_one_source_leave_one_version(rag):
    results = await asyncio.gather(
        *(rag.ingest_text(f"Version {n} of the turbine manual.", source="manual") for n in range(4))
    )
    assert "ready" in {r.status for r in results}
    assert {r.status for r in results} <= {"ready", "busy"}
    assert len(await rag.search("turbine manual version")) == 1


async def test_ingesting_a_folder_reports_each_file(rag, tmp_path):
    (tmp_path / "a.md").write_text(
        "# Pumps\n\nPrime first.\n\n## Safety\n\nWear gloves near the impeller."
    )
    (tmp_path / "b.html").write_text(
        "<html><script>evil()</script><body><p>Invoices are due monthly.</p></body></html>"
    )
    (tmp_path / "c.bin").write_bytes(b"\x00\x01\x02")
    results = {r.source: r for r in await rag.ingest(tmp_path)}
    assert results["a.md"].status == results["b.html"].status == "ready"
    assert "c.bin" not in results
    hit = (await rag.search("gloves impeller"))[0]
    assert (hit.source, hit.heading) == ("a.md", "Pumps > Safety")
    assert "evil" not in (await rag.search("invoices due"))[0].text


async def test_one_broken_file_does_not_stop_the_others(rag, tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "good.txt").write_text("Good content about lanterns.")
    results = {r.source: r for r in await rag.ingest(tmp_path)}
    assert results["bad.pdf"].status == "failed" and results["bad.pdf"].error
    assert results["good.txt"].status == "ready"


async def test_native_reranking_is_refused_where_the_server_lacks_it(rag):
    await rag.ingest_text("Prime the pump.", source="p")
    with pytest.raises(ConfigError, match='rerank="api"'):
        await rag.search("pump", rerank="native")
    with pytest.raises(ValueError, match="rerank"):
        await rag.search("pump", rerank="magic")
