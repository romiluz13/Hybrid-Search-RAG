"""Tests run against a real MongoDB with real search indexes. Only the embedding model is faked."""

import hashlib
import math
import os
import re
import uuid

import pytest
from pymongo.errors import OperationFailure

from hybridrag import HybridRAG, Settings

URI = os.environ.get("HYBRIDRAG_TEST_URI", "mongodb://127.0.0.1:27018/?directConnection=true")


class WordEmbedder:
    """Texts that share words get close vectors, so results are predictable without a model."""

    dimensions = 256

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [1e-6] * self.dimensions
            for word in re.findall(r"\w+", text.lower()):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
            norm = math.sqrt(sum(x * x for x in vector))
            vectors.append([x / norm for x in vector])
        return vectors

    async def embed_chunks(self, chunks: list[str]) -> list[list[float]]:
        return await self._embed(chunks)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]


def failing(code, *labels):
    """A database call that MongoDB answers with this error."""

    async def fail(*_, **__):
        raise OperationFailure("injected", code, {"errorLabels": list(labels)})

    return fail


@pytest.fixture(scope="session")
async def base_rag():
    settings = Settings(
        _env_file=None,
        mongodb_uri=URI,
        mongodb_database=f"hybridrag_test_{uuid.uuid4().hex[:8]}",
        filter_fields="category,year,tenant",
    )
    async with HybridRAG(settings, embedder=WordEmbedder()) as rag:
        await rag.ensure_indexes()
        yield rag
        await rag.db.client.drop_database(settings.mongodb_database)


@pytest.fixture
def rag(base_rag):
    """Each test gets its own workspace in the shared database."""
    return base_rag.scoped(workspace=uuid.uuid4().hex)
