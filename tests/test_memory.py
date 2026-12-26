import json
import uuid

import httpx
import pytest
from conftest import URI, WordEmbedder
from scripted import ScriptedLLM

from hybridrag import ConfigError, HybridRAG, Settings


async def test_a_memory_can_be_recalled_as_soon_as_remember_returns(rag):
    await rag.remember("Prefers metric units", user="dana")
    await rag.remember("Allergic to peanuts", user="dana")
    assert (await rag.recall("which units", user="dana", k=1))[0].text == "Prefers metric units"


async def test_memories_belong_to_one_user_scope_and_workspace(rag):
    await rag.scoped(tenant="a").remember("Likes jazz", user="dana")
    assert await rag.scoped(tenant="a").recall("jazz", user="lee") == []
    assert await rag.scoped(tenant="b").recall("jazz", user="dana") == []
    assert await rag.recall("jazz", user="dana") == []
    assert len(await rag.scoped(tenant="a").recall("jazz", user="dana")) == 1


async def test_a_forgotten_memory_is_gone(rag):
    memory = await rag.remember("Likes jazz", user="dana")
    assert await rag.forget(memory.id, user="lee") is False
    assert await rag.forget(memory.id, user="dana") is True
    assert await rag.recall("jazz", user="dana") == []


async def test_answers_use_what_is_remembered_about_the_user(rag):
    await rag.ingest_text("The pump holds 3 litres.", source="pump.md")
    await rag.remember("Prefers metric units", user="dana")
    llm = ScriptedLLM("3 litres [1].")
    await rag.with_llm(llm).ask("pump units?", user="dana")
    assert "Prefers metric units" in llm.seen[-1][1]


async def test_a_change_of_model_embeds_each_memory_on_its_own():
    """A context model reads one inner list of `inputs` as one document, so users must not share one.

    A run that the model service cuts short keeps what it embedded, and the next one does the rest.
    """
    sent, refused = [], ["Likes jazz"]

    def voyage_api(request):
        inputs = json.loads(request.content)["inputs"]
        sent.append(inputs)
        if inputs[0][0] in refused:
            return httpx.Response(400, text="refused")
        data = []
        for i, text in enumerate(inputs[0]):
            vector = [0.0] * 1024
            vector[("Lisbon" in text) + 2 * ("peanuts" in text)] = 1.0
            data.append({"index": i, "embedding": vector})
        return httpx.Response(200, json={"data": [{"data": data}]})

    database = f"hybridrag_test_{uuid.uuid4().hex[:8]}"
    before = Settings(_env_file=None, mongodb_uri=URI, mongodb_database=database)
    key = Settings(_env_file=None, voyage_api_key="test-key").voyage_api_key
    after = before.model_copy(update={"embedding": "client", "voyage_api_key": key})
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            await rag.remember("Works from Lisbon", user="dana")
            await rag.remember("Allergic to peanuts", user="dana")
            await rag.scoped(workspace="other").remember("Likes jazz", user="lee")
            async with HybridRAG(after) as changed:
                await changed.voyage._http.aclose()
                changed.voyage._http = httpx.AsyncClient(
                    transport=httpx.MockTransport(voyage_api), base_url="http://voyage.test"
                )
                with pytest.raises(ConfigError, match="refused"):
                    await changed.ensure_indexes()
                assert sorted(sent) == [
                    [["Allergic to peanuts"]],
                    [["Likes jazz"]],
                    [["Works from Lisbon"]],
                ]
                sent.clear()
                refused.clear()
                await changed.ensure_indexes()
                assert sent == [[["Likes jazz"]]]
                # Each memory has its own vector, not a neighbour's.
                for text in ("Works from Lisbon", "Allergic to peanuts"):
                    assert (await changed.recall(text, user="dana", k=1))[0].text == text
        finally:
            await rag.db.client.drop_database(database)


async def test_a_change_of_model_embeds_every_memory_once():
    """More memories than one batch holds, and each batch starts after the one before it."""
    asked = []

    class Other(WordEmbedder):
        name = "other-model"

        async def embed_chunks(self, chunks):
            asked.extend(chunks)
            return await super().embed_chunks(chunks)

    database = f"hybridrag_test_{uuid.uuid4().hex[:8]}"
    before = Settings(_env_file=None, mongodb_uri=URI, mongodb_database=database)
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            texts = [f"Fact number {n}" for n in range(20)]
            for text in texts:
                await rag.remember(text, user="dana")
            async with HybridRAG(before, embedder=Other()) as changed:
                await changed.db.command("profile", 2)
                await changed.ensure_indexes()
                await changed.db.command("profile", 0)
            assert sorted(asked) == sorted(texts)
            # Two passes over 20. A batch that searched from the start would read far more.
            reads = {"ns": f"{database}.memories", "op": "query"}
            assert (
                sum([op["docsExamined"] async for op in rag.db["system.profile"].find(reads)]) <= 40
            )
        finally:
            await rag.db.client.drop_database(database)


async def test_a_memory_written_during_a_change_of_model_is_embedded_too():
    """A process still on the old model can add one that sorts before the batch being embedded."""
    asked = []
    database = f"hybridrag_test_{uuid.uuid4().hex[:8]}"
    before = Settings(_env_file=None, mongodb_uri=URI, mongodb_database=database)
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:

        class Other(WordEmbedder):
            name = "other-model"

            async def embed_chunks(self, chunks):
                if not asked:
                    early = await rag.db["memories"].find_one({}, {"_id": 0, "vectors": 0})
                    await rag.db["memories"].insert_one(
                        early | {"_id": "0", "id": "0", "text": "Written late"}
                    )
                asked.extend(chunks)
                return await super().embed_chunks(chunks)

        try:
            await rag.ensure_indexes()
            await rag.remember("Written early", user="dana")
            async with HybridRAG(before, embedder=Other()) as changed:
                await changed.ensure_indexes()
            assert sorted(asked) == ["Written early", "Written late"]
        finally:
            await rag.db.client.drop_database(database)
