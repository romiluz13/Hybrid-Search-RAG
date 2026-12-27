import asyncio
from datetime import datetime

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


async def test_only_files_that_an_older_release_cut_differently_are_embedded_again(
    rag, monkeypatch
):
    runbook = "# Runbook\n\n## Call Dana\n\n## Next\n\nBody."
    dated = {"year": datetime(2026, 1, 1)}
    await rag.ingest_text("# Same\n\nStable text.", source="same", metadata=dated)
    await rag.ingest_text(runbook, source="lost")
    # What 1.1.0 left behind: another fingerprint, and no chunk for the heading without text.
    mine = {"workspace": rag.workspace}
    await rag.store.documents.update_many(mine, {"$set": {"fingerprint": "from 1.1.0"}})
    await rag.store.chunks.delete_one(mine | {"text": "Runbook > Call Dana"})
    await rag.store.documents.update_one(mine | {"source": "lost"}, {"$set": {"chunks": 1}})
    embedded, embed = [], rag.embedder.embed_chunks

    async def noted(chunks):
        embedded.extend(chunks)
        return await embed(chunks)

    monkeypatch.setattr(rag.embedder, "embed_chunks", noted)
    same = await rag.ingest_text("# Same\n\nStable text.", source="same", metadata=dated)
    assert (same.status, same.chunks, same.searchable) == ("unchanged", 1, 1)
    assert embedded == []
    lost = await rag.ingest_text(runbook, source="lost")
    assert (lost.status, lost.chunks) == ("ready", 2)
    assert "Dana" in (await rag.search("call Dana", mode="text"))[0].text


async def test_chunks_that_did_not_change_still_get_new_metadata(rag):
    await rag.ingest_text("Stable text.", source="a.md", metadata={"year": 1})
    for year in (2, True):
        again = await rag.ingest_text("Stable text.", source="a.md", metadata={"year": year})
        assert again.status == "ready"
        assert (await rag.search("stable", filter={"year": year}))[0].source == "a.md"


async def test_a_code_in_an_html_table_is_found_by_exact_search(rag, tmp_path):
    (tmp_path / "errors.html").write_text(
        "<table><tr><td>KX-4480</td><td>Locked account</td></tr></table>"
    )
    await rag.ingest(tmp_path)
    for query in ("4480", "locked"):
        assert [h.source for h in await rag.search(query, mode="text")] == ["errors.html"], query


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


async def test_deleting_a_name_that_several_tenants_use_never_guesses(rag):
    for tenant in ("a", "b"):
        await rag.scoped(tenant=tenant).ingest_text(f"Handbook of {tenant}.", source="h.md")
    with pytest.raises(ValueError, match="2 documents"):
        await rag.delete("h.md")
    first = (await rag.scoped(tenant="a").documents())[0]
    assert await rag.delete(id=first.id)
    assert [d.metadata["tenant"] for d in await rag.documents()] == ["b"]


async def test_a_document_shared_by_tenants_cannot_be_deleted_by_one_of_them(rag):
    await rag.ingest_text("For both.", source="s", metadata={"tenant": ["a", "b"]})
    assert await rag.scoped(tenant="a").search("both")
    with pytest.raises(FilterError, match="shared"):
        await rag.scoped(tenant="a").delete("s")
    assert await rag.scoped(tenant="b").search("both")


async def test_a_file_keeps_its_name_when_the_base_folder_is_given(rag, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.md").write_text("First text.")
    await rag.ingest(tmp_path)
    (tmp_path / "sub" / "x.md").write_text("Second text.")
    await rag.ingest(tmp_path / "sub" / "x.md", base=tmp_path)
    assert [d.source for d in await rag.documents()] == ["sub/x.md"]
    with pytest.raises(ValueError, match="inside"):
        await rag.ingest(tmp_path / "sub", base=tmp_path / "sub" / "x.md")


@pytest.mark.parametrize("scope", [{"workspace": ""}, {"tenant": ""}])
def test_an_empty_scope_is_refused(rag, scope):
    with pytest.raises(FilterError, match="empty"):
        rag.scoped(**scope)


def test_a_scope_cannot_be_changed_by_a_value_that_only_looks_equal(rag):
    with pytest.raises(FilterError, match="already limited"):
        rag.scoped(tenant=1).scoped(tenant=True)


@pytest.mark.parametrize("mode", ["text", "hybrid", "vector"])
async def test_very_long_questions_work(rag, mode):
    await rag.ingest_text("The Zephyr pump.", source="p")
    for question in (
        "zephyr " + " ".join(f"word{i}" for i in range(1500)),
        "zephyr " + "".join(chr(0x4E00 + i) for i in range(3000)),
    ):
        assert (await rag.search(question, mode=mode))[0].source == "p"


async def test_score_fusion_uses_the_weights_and_reports_ranks(rag):
    await rag.ingest_text("zephyr zephyr zephyr", source="words")
    await rag.ingest_text("zephyr pump manual for the quiet workshop", source="long")
    hits = await rag.search("zephyr", fusion="score", vector_weight=0.5)
    assert {h.source for h in hits} == {"words", "long"}
    assert all(set(h.ranks) == {"vector", "text"} for h in hits)
    assert sorted(h.ranks["text"] for h in hits) == [1, 2]
    only_text = await rag.search("zephyr", fusion="score", vector_weight=0)
    text = await rag.search("zephyr", mode="text")
    assert [h.source for h in only_text] == [h.source for h in text]


async def test_native_reranking_does_not_pretend_to_cover_the_graph(rag):
    with pytest.raises(ValueError, match="graph"):
        await rag.search("pump", mode="graph", rerank="native")


async def test_views_share_one_model_client(rag, monkeypatch):
    made = []
    monkeypatch.setattr("hybridrag.rag.connect", lambda settings: made.append(1) or object())
    fresh = type(rag)(rag.settings, embedder=rag.embedder)
    views = [fresh.scoped(tenant=t) for t in ("a", "b")]
    assert views[0].llm is views[1].llm is fresh.llm
    assert made == [1]
    await fresh.close()


@pytest.mark.parametrize("value", [{"$ne": "x"}, ["a", "b"], 1.5, None])
def test_a_scope_is_one_plain_value(rag, value):
    with pytest.raises(FilterError):
        rag.scoped(tenant=value)


async def test_a_view_cannot_write_a_value_that_only_looks_like_its_scope(rag):
    with pytest.raises(FilterError, match="can only write"):
        await rag.scoped(tenant=1).ingest_text("x", source="x", metadata={"tenant": True})


@pytest.mark.parametrize(
    "words", ["alpha beta " * 900, "\U0001f600" * 1400, "".join(map(chr, range(0x20000, 0x20BB8)))]
)
async def test_long_questions_of_any_script_work(rag, words):
    await rag.ingest_text("The Zephyr pump.", source="p")
    assert (await rag.search("zephyr " + words, mode="text"))[0].source == "p"


async def test_a_reranker_never_gets_more_than_the_candidates(rag, monkeypatch):
    await rag.ingest_text("Zephyr pump.", source="visible")
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 0)
    large = "\n\n".join(f"# Part {i}\n\nZephyr pump part {i}." for i in range(120))
    await rag.ingest_text(large, source="large")
    monkeypatch.undo()
    for i in range(12):
        await rag.ingest_text(f"Zephyr note {i}.", source=f"n{i}")
    sent = []

    class Reranker:
        async def rerank(self, query, texts):
            sent.append(len(texts))
            return [(i, 1.0) for i in range(len(texts))]

    view = rag.scoped()
    view._clients = {"voyage": Reranker()}
    await view.search("Zephyr", k=5, candidates=10, rerank="api")
    assert 5 <= sent[0] <= 10


async def test_two_sources_with_the_same_text_are_two_documents(rag):
    for source in ("one", "two"):
        await rag.ingest_text("The very same text.", source=source)
    await rag.delete("one")
    assert [h.source for h in await rag.search("same text")] == ["two"]


async def test_native_ranks_are_the_places_after_reranking(rag, monkeypatch):
    await rag.ingest_text("Zephyr pump.", source="a")
    await rag.ingest_text("Zephyr zephyr zephyr.", source="b")
    reverse = [{"$sort": {"source": -1}}]
    monkeypatch.setattr("hybridrag.search.native_rerank", lambda *_: reverse)
    for mode in ("hybrid", "text", "vector"):
        hits = await rag.search("zephyr", mode=mode, rerank="native")
        assert [(h.source, h.ranks) for h in hits] == [("b", {"rerank": 1}), ("a", {"rerank": 2})]
