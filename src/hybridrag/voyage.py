"""Voyage AI models: embeddings created by this library, and reranking."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

import httpx

from .config import Settings
from .types import ConfigError

DIMENSIONS = 1024
# The API reads up to 32,000 tokens of context per request, and 120,000 tokens of separate texts.
# At most one token per character almost always holds, in any language.
_CONTEXT_CHARS, _BATCH_CHARS = 30_000, 120_000


class Embedder(Protocol):
    """Anything that turns text into vectors. Pass your own to `HybridRAG(embedder=...)`.

    Give it a `name` and change that name whenever its vectors change. They can have any length: the
    library scales them to length 1, so only their direction counts.
    """

    name: str
    dimensions: int

    async def embed_chunks(self, chunks: list[str]) -> list[list[float]]:
        """Embed the chunks of one document, in order."""
        ...

    async def embed_query(self, text: str) -> list[float]: ...


class Voyage:
    """The Voyage API, on MongoDB's endpoint for Atlas keys (`al-...`) or on Voyage's own."""

    dimensions = DIMENSIONS

    def __init__(self, settings: Settings):
        if settings.voyage_api_key is None:
            raise ConfigError(
                "VOYAGE_API_KEY is not set. Create a model API key in Atlas or at voyageai.com."
            )
        key = settings.voyage_api_key.get_secret_value()
        default = (
            "https://ai.mongodb.com/v1" if key.startswith("al-") else "https://api.voyageai.com/v1"
        )
        self.name = self.model = settings.model
        self.rerank_model = settings.rerank_model
        self._http = httpx.AsyncClient(
            base_url=(settings.voyage_base_url or default).rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=60,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(6):
            try:
                response = await self._http.post(path, json=body)
            except httpx.TransportError:
                if attempt == 5:
                    raise
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code != 429 and response.status_code < 500:
                    raise ConfigError(
                        f"Voyage {path} returned {response.status_code}: {response.text[:300]}"
                    )
            await asyncio.sleep(min(2**attempt, 20) / 2)
        raise ConfigError(f"Voyage {path} kept failing; try again later")

    async def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        if "context" in self.model:
            body = {"inputs": [texts], "input_type": kind, "model": self.model}
            data = (await self._post("/contextualizedembeddings", body))["data"][0]["data"]
        else:
            data = (
                await self._post(
                    "/embeddings", {"input": texts, "input_type": kind, "model": self.model}
                )
            )["data"]
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]

    async def embed_chunks(self, chunks: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        batch: list[str] = []
        most = _CONTEXT_CHARS if "context" in self.model else _BATCH_CHARS
        for chunk in chunks:
            if batch and (sum(map(len, batch)) + len(chunk) > most or len(batch) == 500):
                vectors += await self._embed(batch, "document")
                batch = []
            batch.append(chunk)
        return vectors + (await self._embed(batch, "document") if batch else [])

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]

    async def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        body = {"query": query, "documents": texts, "model": self.rerank_model}
        data = (await self._post("/rerank", body))["data"]
        return [(item["index"], item["relevance_score"]) for item in data]
