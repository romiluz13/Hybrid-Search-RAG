"""Waiting for the search indexes with a Voyage key that allows 3 requests a minute.

With automated embeddings every question to the vector index is an embedding request.
"""

import pytest
from pymongo.errors import OperationFailure

from hybridrag import NotReadyError

# What MongoDB 9.0.9 answers when the Voyage API answers 429.
LIMITED = (
    "Executor error during aggregate command on namespace: hybridrag.chunks :: caused by :: "
    "Embedding provider rate limit exceeded, retry later"
)


@pytest.fixture
def automated(rag, monkeypatch):
    """The test database as if MongoDB created the embeddings, within `automated.allowed` requests."""

    class Automated:
        allowed, asked = 0, 0
        error = OperationFailure(LIMITED, 8)

    state = Automated()
    definitions = rag.store._definitions()  # the indexes stay the ones of the test database
    monkeypatch.setattr(rag.store, "_definitions", lambda: definitions)
    monkeypatch.setattr(rag.store, "auto", True)
    for collection in (rag.store.chunks, rag.store.memories):

        async def aggregate(pipeline, real=collection.aggregate):
            stage = pipeline[0].get("$vectorSearch")
            if stage and "query" in stage:
                state.asked += 1
                if state.asked > state.allowed:
                    raise state.error
                stage = dict(stage)
                vector = await rag.embedder.embed_query(stage.pop("query")["text"])
                stage |= {"path": rag.store.vector_path, "queryVector": vector}
                pipeline = [{"$vectorSearch": stage}, *pipeline[1:]]
            return await real(pipeline)

        monkeypatch.setattr(collection, "aggregate", aggregate)
    return state


async def test_an_ingest_leaves_enough_requests_for_a_search(rag, automated):
    automated.allowed = 2  # of the 3, MongoDB used one to embed the document
    assert (await rag.ingest_text("The Zephyr pump.", source="p")).status == "ready"
    assert (await rag.search("zephyr", mode="vector"))[0].source == "p"


async def test_a_memory_leaves_enough_requests_to_recall_it(rag, automated):
    automated.allowed = 2
    await rag.remember("Prefers metric units", user="dana")
    assert (await rag.recall("units", user="dana"))[0].text == "Prefers metric units"


async def test_reaching_the_limit_means_not_ready_yet(rag, automated, monkeypatch):
    monkeypatch.setattr(rag.store.settings, "ready_timeout", 1)
    waiting = await rag.ingest_text("The Zephyr pump.", source="p")
    assert (waiting.status, waiting.searchable) == ("indexing", 0)
    with pytest.raises(NotReadyError, match="was saved"):
        await rag.remember("Prefers metric units", user="dana")
    automated.allowed = 100
    assert await rag.repair() == 1
    assert (await rag.search("zephyr", mode="vector"))[0].source == "p"


async def test_any_other_error_while_waiting_is_raised(rag, automated):
    automated.error = OperationFailure("the API key is not valid", 8)
    with pytest.raises(OperationFailure, match="not valid"):
        await rag.ingest_text("The Zephyr pump.", source="p")
    with pytest.raises(OperationFailure, match="not valid"):
        await rag.remember("Prefers metric units", user="dana")


async def test_waiting_for_a_memory_does_not_embed_it_again(rag, monkeypatch):
    async def embed_query(text):
        pytest.fail("the vector was known already")

    monkeypatch.setattr(rag.embedder, "embed_query", embed_query)
    await rag.remember("Prefers metric units", user="dana")
