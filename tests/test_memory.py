import json
import uuid

import httpx
from conftest import URI, WordEmbedder
from scripted import ScriptedLLM

from hybridrag import HybridRAG, Settings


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
    """A context model reads one inner list of `inputs` as one document, so users must not share one."""
    sent = []

    def voyage_api(request):
        inputs = json.loads(request.content)["inputs"]
        sent.append(inputs)
        vector = [1.0] + [0.0] * 1023
        data = [{"index": i, "embedding": vector} for i in range(len(inputs[0]))]
        return httpx.Response(200, json={"data": [{"data": data}]})

    database = f"hybridrag_test_{uuid.uuid4().hex[:8]}"
    before = Settings(_env_file=None, mongodb_uri=URI, mongodb_database=database)
    after = before.model_copy(update={"embedding": "client"})
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            await rag.remember("Works from Lisbon", user="dana")
            await rag.scoped(workspace="other").remember("Allergic to peanuts", user="lee")
            key = Settings(_env_file=None, voyage_api_key="test-key").voyage_api_key
            async with HybridRAG(after.model_copy(update={"voyage_api_key": key})) as changed:
                await changed.voyage._http.aclose()
                changed.voyage._http = httpx.AsyncClient(
                    transport=httpx.MockTransport(voyage_api), base_url="http://voyage.test"
                )
                await changed.ensure_indexes()
            assert sorted(sent) == [[["Allergic to peanuts"]], [["Works from Lisbon"]]]
        finally:
            await rag.db.client.drop_database(database)
