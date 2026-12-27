import asyncio
import uuid

import httpx
import pytest
from conftest import URI, WordEmbedder, failing
from pymongo.errors import AutoReconnect, OperationFailure
from scripted import ScriptedLLM

from hybridrag import ConfigError, HybridRAG, NotReadyError, Settings
from hybridrag.api import create_app


def settings(**more):
    return Settings(
        _env_file=None,
        mongodb_uri=URI,
        mongodb_database=f"hybridrag_test_{uuid.uuid4().hex[:8]}",
        **more,
    )


@pytest.mark.parametrize(
    "old", ["ingested_chunks", "acme_text_chunks", "text_chunks", "full_docs", "doc_status"]
)
async def test_a_database_from_0_4_is_never_written_to(old):
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        await rag.db.create_collection(old)
        try:
            with pytest.raises(ConfigError, match="hybridrag 0"):
                await rag.ensure_indexes()
            assert await rag.db.list_collection_names() == [old]
        finally:
            await rag.db.client.drop_database(rag.db.name)


async def test_using_a_database_before_setup_says_what_to_run():
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        with pytest.raises(NotReadyError, match="hybridrag setup"):
            await rag.search("x")
        with pytest.raises(NotReadyError, match="hybridrag setup"):
            await rag.ingest_text("x", source="x")
        assert rag.db.name not in await rag.db.client.list_database_names()


def test_empty_environment_values_count_as_unset(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "")
    monkeypatch.setenv("VOYAGE_API_KEY", "")
    found = Settings(_env_file=None)
    assert found.mongodb_uri.get_secret_value().startswith("mongodb://127.0.0.1")
    assert found.voyage_api_key is None
    assert "secret" not in repr(Settings(_env_file=None, voyage_api_key="secret"))


async def test_a_new_filter_field_works_as_soon_as_setup_returns():
    before = settings(filter_fields="year")
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            await rag.ingest_text(
                "Red widget", source="w", metadata={"year": 2026, "colour": "red"}
            )
            after = before.model_copy(update={"filter_fields": "year,colour"})
            async with HybridRAG(after, embedder=WordEmbedder()) as changed:
                for mode in ("vector", "text"):
                    with pytest.raises(NotReadyError, match="hybridrag setup"):
                        await changed.search("widget", filter={"colour": "red"}, mode=mode)
                await changed.ensure_indexes()
                for mode in ("vector", "text", "hybrid"):
                    assert (
                        len(await changed.search("widget", filter={"colour": "red"}, mode=mode))
                        == 1
                    ), mode
        finally:
            await rag.db.client.drop_database(rag.db.name)


async def test_message_expiry_can_be_changed_and_turned_off():
    first = settings(message_ttl_days=30)
    async with HybridRAG(first, embedder=WordEmbedder()) as rag:
        try:
            for days in (30, 7, None):
                changed = first.model_copy(update={"message_ttl_days": days})
                async with HybridRAG(changed, embedder=WordEmbedder()) as view:
                    await view.ensure_indexes()
                    found = (await view.store.messages.index_information()).get("ttl", {})
                    assert found.get("expireAfterSeconds") == (days and days * 86400)
        finally:
            await rag.db.client.drop_database(rag.db.name)


async def test_an_index_that_disappears_is_reported_not_answered_with_nothing():
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            await rag.ingest_text("The Zephyr pump.", source="p")
            assert await rag.search("zephyr")
            for name in (rag.store.vector_index, "chunks_text"):
                await rag.store.chunks.drop_search_index(name)
            while [i async for i in await rag.store.chunks.list_search_indexes()]:
                await asyncio.sleep(0.2)
            for mode in ("vector", "text", "hybrid"):
                # A dropped index can answer for another moment. It must never say "nothing found".
                with pytest.raises(NotReadyError, match="hybridrag setup"):
                    while await rag.search("zephyr", mode=mode):
                        await asyncio.sleep(0.2)
                    pytest.fail("a missing index looked like an empty result")
        finally:
            await rag.db.client.drop_database(rag.db.name)


async def test_vectors_of_two_models_never_mix():
    class Other(WordEmbedder):
        name = "other-model"

    before = settings()
    async with HybridRAG(before, embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            await rag.ingest_text("The Zephyr pump.", source="p")
            await rag.remember("Works from Lisbon", user="dana")
            async with HybridRAG(before, embedder=Other()) as changed:
                with pytest.raises(NotReadyError, match="hybridrag setup"):
                    await changed.search("zephyr")
                await changed.ensure_indexes()
                assert (await changed.documents())[0].status == "outdated"
                with pytest.raises(NotReadyError, match="ingest"):
                    await changed.search("zephyr", mode="vector")
                assert (await changed.recall("Lisbon", user="dana"))[0].text == "Works from Lisbon"
                assert (await changed.ingest_text("The Zephyr pump.", source="p")).status == "ready"
                assert (await changed.search("zephyr", mode="vector"))[0].source == "p"
                assert (await changed.documents())[0].status == "ready"
        finally:
            await rag.db.client.drop_database(rag.db.name)


async def test_setup_builds_a_failed_index_again(monkeypatch):
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        try:
            await rag.ensure_indexes()
            before = {
                i["name"]: i["id"] async for i in await rag.store.chunks.list_search_indexes()
            }
            real, calls = rag.store.index_states, []

            async def failed_once():
                states = await real()
                if not calls:
                    states["chunks_text"]["status"] = "FAILED"
                calls.append(1)
                return states

            monkeypatch.setattr(rag.store, "index_states", failed_once)
            await rag.ensure_indexes()
            after = {i["name"]: i["id"] async for i in await rag.store.chunks.list_search_indexes()}
            assert after["chunks_text"] != before["chunks_text"]
            assert after[rag.store.vector_index] == before[rag.store.vector_index]
        finally:
            await rag.db.client.drop_database(rag.db.name)


def test_a_wrong_setting_never_shows_its_value():
    with pytest.raises(ValueError, match="must start with") as error:
        Settings(_env_file=None, mongodb_uri="mongo://bob:hunter2@host/")
    assert "hunter2" not in str(error.value)


def test_a_chunk_size_that_embedding_would_cut_is_refused():
    with pytest.raises(ValueError, match="30000"):
        Settings(_env_file=None, chunk_chars=60_000)


@pytest.mark.parametrize("weight", [-0.1, 1.1, 2, float("nan")])
async def test_a_vector_weight_outside_its_range_is_refused(rag, weight):
    with pytest.raises(ValueError, match="between 0 and 1"):
        await rag.search("x", vector_weight=weight)


async def test_health_is_not_ready_before_setup():
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        transport = httpx.ASGITransport(app=create_app(rag))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
            reply = await http.get("/api/health")
    assert reply.status_code == 503 and reply.json()["ready"] is False
    assert reply.json()["indexes"]["chunks_text"]["status"] == "MISSING"


# What MongoDB 9 answers when it sheds load (RateLimitExceeded), and when a user may not ask.
SHED = (449, "SystemOverloadedError", "RetryableError")
NOT_AUTHORISED = (13,)


@pytest.mark.parametrize("error", [SHED, NOT_AUTHORISED], ids=["overloaded", "not allowed"])
async def test_a_database_error_is_not_reported_as_a_server_without_search(error, monkeypatch):
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        monkeypatch.setattr(rag.store.chunks, "list_search_indexes", failing(*error))
        with pytest.raises(OperationFailure) as raised:
            await rag.search("x")
        assert raised.value.code == error[0]


# 31082 SearchNotEnabled: a 9.0.9 server without mongot. 115: a 7.0 server outside Atlas (SERVER-78831).
# 40324: too old to know the stage.
@pytest.mark.parametrize("code", [31082, 115, 40324])
async def test_a_server_without_search_still_says_what_to_run(code, monkeypatch):
    async with HybridRAG(settings(), embedder=WordEmbedder()) as rag:
        monkeypatch.setattr(rag.store.chunks, "list_search_indexes", failing(code))
        with pytest.raises(ConfigError, match="hybridrag up"):
            await rag.search("x")


def http_client(rag):
    # A server logs what is raised after a stream has started; the client still gets the events.
    transport = httpx.ASGITransport(app=create_app(rag), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1")


@pytest.mark.parametrize(
    "error, retry_after", [(SHED, "10"), (NOT_AUTHORISED, None)], ids=["overloaded", "other"]
)
async def test_the_api_says_when_the_database_is_overloaded(rag, monkeypatch, error, retry_after):
    for name in ("aggregate", "list_search_indexes"):
        monkeypatch.setattr(rag.store.chunks, name, failing(*error))
    said = "overloaded" if retry_after else "the database failed (OperationFailure)"
    async with http_client(rag) as http:
        for reply in (
            await http.post("/api/search", json={"query": "x"}),
            await http.get("/api/health"),
        ):
            assert reply.status_code == 503 and said in reply.json()["error"]
            assert reply.headers.get("retry-after") == retry_after
        # An answer is streamed, so its status is already sent and the event has to say it.
        asked = await http.post("/api/ask", json={"question": "x?"})
    assert asked.text.startswith("event: error")
    assert ("overloaded" in asked.text) == bool(retry_after)


async def test_an_agent_does_not_answer_around_an_overloaded_database(rag, monkeypatch):
    monkeypatch.setattr(rag.store.chunks, "aggregate", failing(*SHED))
    llm = ScriptedLLM([("search", {"query": "pump"})], "I found nothing about it.")
    with pytest.raises(OperationFailure):
        await rag.with_llm(llm).agent("What about the pump?")


async def test_a_lost_connection_is_not_called_an_overload(rag, monkeypatch):
    # PyMongo puts the overload label on a refused or reset new connection too, which is also what a
    # stopped server looks like. Only an answer from the server proves that it shed the request.
    async def unreachable(*_, **__):
        labels = ["SystemOverloadedError", "RetryableError"]
        raise AutoReconnect("connection refused", {"errorLabels": labels})

    monkeypatch.setattr(rag.store.chunks, "aggregate", unreachable)
    async with http_client(rag) as http:
        reply = await http.post("/api/search", json={"query": "x"})
    assert reply.json()["error"] == "the database failed (AutoReconnect)"
    assert "retry-after" not in reply.headers


async def test_a_file_refused_by_an_overloaded_database_says_so(rag, monkeypatch):
    monkeypatch.setattr(rag.store.chunks, "insert_many", failing(*SHED))
    result = await rag.ingest_text("Orion depends on Lyra.", source="o")
    assert result.status == "failed"
    assert result.error.startswith("the database is overloaded")


async def test_a_saved_memory_is_not_reported_as_refused(rag, monkeypatch):
    # The write is done when the check for searchability is shed: "try again" would store it twice.
    monkeypatch.setattr(rag.store.memories, "aggregate", failing(*SHED))
    with pytest.raises(NotReadyError, match="was saved"):
        await rag.remember("Prefers metric units", user="dana")
    assert await rag.store.memories.count_documents({"workspace": rag.workspace}) == 1
