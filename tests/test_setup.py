import uuid

import pytest
from conftest import URI, WordEmbedder

from hybridrag import ConfigError, HybridRAG, NotReadyError, Settings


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
