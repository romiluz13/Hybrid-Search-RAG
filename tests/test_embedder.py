"""Embedders that a caller brings along."""

import uuid

from conftest import URI

from hybridrag import HybridRAG, Settings

KNOWN = {"exact": [1.0, 0.0], "long": [50.0, 50.0], "nothing": [0.0, 0.0], "query": [0.01, 0.0]}


class Compass:
    """Vectors in two dimensions whose lengths say nothing about the meaning."""

    dimensions = 2

    async def embed_chunks(self, chunks):
        return [KNOWN[text] for text in chunks]

    async def embed_query(self, text):
        return KNOWN[text]


async def test_the_length_of_a_vector_does_not_change_its_rank():
    database = f"hybridrag_test_{uuid.uuid4().hex[:8]}"
    settings = Settings(_env_file=None, mongodb_uri=URI, mongodb_database=database)
    async with HybridRAG(settings, embedder=Compass()) as rag:
        try:
            await rag.ensure_indexes()
            for text in ("long", "exact", "nothing"):
                # A vector of zeros has no direction. It is stored as it is, so the text is not lost.
                assert (await rag.ingest_text(text, source=text)).status == "ready"
                await rag.remember(text, user="dana")
            hits = await rag.search("query", mode="vector")
            assert [h.source for h in hits] == ["exact", "long", "nothing"]
            assert all(0 <= h.score <= 1.001 for h in hits)
            memories = await rag.recall("query", user="dana")
            assert [m.text for m in memories] == ["exact", "long", "nothing"]
            assert (await rag.search("nothing", mode="text"))[0].source == "nothing"
            assert len(await rag.search("nothing", mode="vector")) == 3
        finally:
            await rag.db.client.drop_database(database)


async def test_vectors_of_another_length_from_an_older_release_are_replaced(rag):
    await rag.ingest_text("The Zephyr pump.", source="p")
    mine = {"workspace": rag.workspace}
    path = rag.store.vector_path
    vector = (await rag.store.chunks.find_one(mine))["vectors"][rag.store.embedded_by]
    await rag.store.chunks.update_one(mine, {"$set": {path: [50 * x for x in vector]}})
    await rag.store.documents.update_one(mine, {"$set": {"fingerprint": "from 1.1.0"}})
    assert (await rag.ingest_text("The Zephyr pump.", source="p")).status == "ready"
    assert (await rag.search("zephyr", mode="vector"))[0].score <= 1.001
    assert (await rag.ingest_text("The Zephyr pump.", source="p")).status == "unchanged"
