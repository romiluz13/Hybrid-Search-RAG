"""Real models. `voyage` tests call the embedding service, `llm` tests call a real language model."""

import os
import uuid

import pytest
from conftest import URI

from hybridrag import HybridRAG, Settings
from hybridrag.llm import Tool, connect

KEY = os.environ.get("VOYAGE_API_KEY")
LLM_URL = os.environ.get("LLM_TEST_BASE_URL", "")
MODEL = os.environ.get("LLM_TEST_MODEL", "lfm3:1.7b")

DOCS = {
    "leave.md": "Employees receive twenty five days of paid annual leave each year.",
    "vpn.md": "Error KX-4471 means the VPN certificate has expired. Renew it in the self-service portal.",
    "fire.md": "In case of fire, leave the building through the nearest exit and gather at the north car park.",
}


def settings(**more):
    return Settings(
        _env_file=None,
        mongodb_uri=URI,
        mongodb_database=f"hybridrag_live_{uuid.uuid4().hex[:8]}",
        voyage_api_key=KEY,
        **more,
    )


@pytest.mark.voyage
@pytest.mark.parametrize("embedding", ["auto", "client"])
async def test_real_embeddings_find_meaning_words_and_memories(embedding):
    async with HybridRAG(settings(embedding=embedding, filter_fields="team")) as rag:
        try:
            await rag.ensure_indexes()
            for source, text in DOCS.items():
                assert (
                    await rag.ingest_text(text, source=source, metadata={"team": "hr"})
                ).status == "ready"
            assert (await rag.search("how much holiday do I get?", mode="vector"))[
                0
            ].source == "leave.md"
            assert (await rag.search("KX-4471"))[0].source == "vpn.md"
            assert (await rag.search("where do we meet in an emergency?", rerank="api"))[
                0
            ].source == "fire.md"
            assert await rag.search("holiday", filter={"team": "it"}) == []
            await rag.remember("Works from Lisbon", user="dana")
            assert (await rag.recall("which city?", user="dana"))[0].text == "Works from Lisbon"
        finally:
            await rag.db.client.drop_database(rag.db.name)


def model_settings(provider):
    if provider == "openai":
        return {
            "llm_provider": "openai",
            "openai_base_url": f"{LLM_URL}/v1",
            "llm_model": MODEL,
            "llm_reasoning_effort": "none",
        }
    return {
        "llm_provider": "anthropic",
        "anthropic_base_url": LLM_URL,
        "anthropic_api_key": "unused",
        "llm_model": MODEL,
    }


@pytest.mark.llm
async def test_a_real_model_answers_with_a_checked_citation(base_rag, rag):
    for source, text in DOCS.items():
        await rag.ingest_text(text, source=source)
    rag = rag.with_llm(connect(rag.settings.model_copy(update=model_settings("openai"))))
    answer = await rag.ask("What does error KX-4471 mean?", mode="text")
    assert "certificate" in answer.text.lower()
    assert answer.citations and answer.sources[answer.citations[0] - 1].source == "vpn.md"


@pytest.mark.llm
async def test_a_real_model_runs_the_agent(rag):
    for source, text in DOCS.items():
        await rag.ingest_text(text, source=source)
    rag = rag.with_llm(connect(rag.settings.model_copy(update=model_settings("openai"))))
    answer = await rag.agent("What does error KX-4471 mean?")
    assert answer.steps and "vpn.md" in {s.source for s in answer.sources}
    assert "certificate" in answer.text.lower() and answer.model == MODEL


@pytest.mark.llm
async def test_a_real_model_builds_the_graph(rag):
    rag = rag.with_llm(connect(rag.settings.model_copy(update=model_settings("openai"))))
    result = await rag.ingest_text("The Orion service depends on Lyra.", source="orion", graph=True)
    assert result.status == "ready", result.error
    assert any(
        {"Orion", "Lyra"} <= set(f"{n.source} {n.target}".split())
        for n in await rag.neighbors("Lyra")
    )


@pytest.mark.llm
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_both_sdks_call_a_tool_and_use_its_result(provider):
    llm = connect(settings(**model_settings(provider)))
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    chat = llm.chat(
        "Use the weather tool, then answer in one short sentence.",
        [Tool("weather", "Current weather of a city", schema)],
    )
    chat.user("What is the weather in Paris right now?")
    async for _ in chat.turn():
        pass
    assert [c.name for c in chat.calls] == ["weather"] and "Paris" in chat.calls[0].arguments[
        "city"
    ]
    chat.results([(chat.calls[0], "Snow, minus 3 degrees")])
    async for _ in chat.turn():
        pass
    assert not chat.calls and "snow" in chat.text.lower()
