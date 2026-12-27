import asyncio

import pytest
from scripted import ScriptedLLM

FACTS = {
    "Orion depends": [("Orion", "depends on", "Lyra")],
    "Lyra is maintained": [("Lyra", "is maintained by", "Team Falcon")],
    "Falcon sits": [("Team Falcon", "sits in", "Haifa")],
}


async def build(rag, **metadata):
    rag = rag.with_llm(ScriptedLLM(relations=FACTS))
    await rag.ingest_text("Orion depends on Lyra.", source="orion", metadata=metadata, graph=True)
    await rag.ingest_text(
        "Lyra is maintained by Team Falcon.", source="lyra", metadata=metadata, graph=True
    )
    await rag.ingest_text(
        "Team Falcon sits in Haifa.", source="falcon", metadata=metadata, graph=True
    )
    return rag


async def test_graph_search_reaches_a_passage_that_shares_no_words_with_the_question(rag):
    rag = await build(rag)
    await rag.ingest_text("Unrelated gardening advice.", source="garden")
    hits = await rag.search("Orion", mode="graph", k=3)
    assert hits[0].source == "orion"
    assert {"orion", "lyra", "falcon"} == {h.source for h in hits}
    assert next(h for h in hits if h.source == "lyra").ranks["graph"]


async def test_the_same_documents_give_the_same_order_every_time(rag):
    # All three weigh the same in the graph, so the search decides the order. The question shares a
    # clearly different number of words with each: two that share none are ordered by the noise of
    # the quantized vector index, which moves whenever anything else is written.
    async def ranks(n):
        copy = await build(rag.scoped(workspace=f"{rag.workspace}-{n}"))
        hits = await copy.search("Team Falcon sits in Haifa", mode="graph")
        return [(h.source, h.ranks["graph"]) for h in hits]

    first, *others = await asyncio.gather(*(ranks(n) for n in range(8)))
    assert first == [("falcon", 1), ("lyra", 2), ("orion", 3)]
    assert all(other == first for other in others)


async def test_neighbors_lists_the_relations_of_a_name_and_where_they_were_found(rag):
    rag = await build(rag)
    found = {(n.source, n.relation, n.target) for n in await rag.neighbors("lyra")}
    assert found == {("Orion", "depends on", "Lyra"), ("Lyra", "is maintained by", "Team Falcon")}
    assert await rag.neighbors("nobody") == []


async def test_the_graph_never_crosses_a_scope(rag):
    a, b = (
        await build(rag.scoped(tenant="a")),
        rag.scoped(tenant="b").with_llm(ScriptedLLM(relations=FACTS)),
    )
    await b.ingest_text("Orion depends on Lyra.", source="orion", graph=True)
    assert {h.source for h in await b.search("Orion", mode="graph")} == {"orion"}
    assert len(await b.neighbors("Lyra", depth=2)) == 1
    assert await b.neighbors("Team Falcon") == []
    assert len(await a.neighbors("Lyra", depth=2)) == 3


async def test_the_graph_follows_edits_and_deletes(rag):
    rag = await build(rag)
    await rag.ingest_text("Lyra is retired.", source="lyra", graph=True)
    assert [(n.source, n.target) for n in await rag.neighbors("Lyra")] == [("Orion", "Lyra")]
    await rag.delete("orion")
    assert await rag.neighbors("Lyra") == []


async def test_only_new_chunks_are_sent_to_the_model(rag):
    llm = ScriptedLLM(relations=FACTS)
    rag = rag.with_llm(llm)
    await rag.ingest_text("# A\n\nOrion depends on Lyra.\n\n# B\n\nOld.", source="d", graph=True)
    await rag.ingest_text("# A\n\nOrion depends on Lyra.\n\n# B\n\nNew.", source="d", graph=True)
    assert [t.split("\n\n")[1] for t in llm.extracted].count("Orion depends on Lyra.") == 1
    assert len(await rag.neighbors("Orion")) == 1


async def test_a_name_with_thousands_of_relations_stays_bounded(rag):
    await rag.with_llm(ScriptedLLM(relations=FACTS)).ingest_text(
        "Orion depends on Lyra.", source="orion", graph=True
    )
    row = await rag.store.relations.find_one({"workspace": rag.workspace})
    row.pop("_id")
    await rag.store.relations.insert_many(
        [
            {**row, "_id": f"{rag.workspace}{i}", "keys": ["orion", f"n{i}"], "target": f"N{i}"}
            for i in range(10_000)
        ]
    )
    assert len(await rag.neighbors("Orion", limit=25)) == 25
    assert (await rag.search("Orion", mode="graph"))[0].source == "orion"


async def test_a_failing_model_reports_the_document_and_keeps_the_rest(rag):
    class Broken(ScriptedLLM):
        async def extract(self, system, text, schema):
            raise RuntimeError("model is down")

    result = await rag.with_llm(Broken()).ingest_text(
        "Orion depends on Lyra.", source="o", graph=True
    )
    assert result.status == "failed" and "model is down" in result.error
    with pytest.raises(Exception, match="LLM"):
        await rag.ingest_text("x", source="x", graph=True)


async def test_a_walk_does_not_pass_through_a_version_that_is_not_shown_yet(rag, monkeypatch):
    facts = {**FACTS, "Lyra uses Falcon": [("Lyra", "uses", "Falcon")]}
    rag = rag.with_llm(ScriptedLLM(relations=facts))
    await rag.ingest_text("Lyra uses Falcon.", source="falcon", graph=True)
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 0)
    waiting = await rag.ingest_text("Orion depends on Lyra.", source="orion", graph=True)
    monkeypatch.undo()
    assert waiting.status == "indexing"
    assert await rag.neighbors("Orion", depth=2) == []
    await rag.repair()
    assert len(await rag.neighbors("Orion", depth=2)) == 2
