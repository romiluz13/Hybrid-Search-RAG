# 0009: A small core on MongoDB 9

- **Status**: Accepted
- **Date**: 2026-12-25

## Context

Versions up to 0.4.0 carried a copy of LightRAG, about 42,000 lines. Metadata filters and tenant limits could not be applied to its graph modes, documents were stored and embedded twice, and re-ingesting a changed file left the old text behind. MongoDB now does most of that work itself: embeddings, fusion, and filtered graph walks.

## Decision

Replace the engine with a core that sends MongoDB pipelines and little else.

- One copy of each chunk. `workspace` is a field, not a collection prefix (replaces 0007).
- One filter language, compiled for both search indexes (replaces 0005 and 0006).
- A document switches versions in a single update, after its chunks are proven searchable. Versions share no rows. We tried sharing unchanged chunks to save embeddings, and reviews found ways for one version to change or delete what another one showed.
- Relations have no separate entity collection: a name exists only through relations you may see.
- No prompt registry (replaces 0004). The three prompts live next to the code that uses them.
- Hybrid search with `$rankFusion`, weighted 0.9 to 0.1 for vectors, is the default. It beat vector search on exact names and tied elsewhere. This replaces the `$scoreFusion` default of 0008, which nothing we measured supported. (Noted in 1.0.1: the NFCorpus run among those measurements counted both of its relevance grades as 1.)
- There is no fallback that merges results in client code (amends 0001).
- The Voyage models are used with 1,024 dimensions. Other sizes need your own `Embedder` (amends 0002).

## Consequences

- 0.4.0 users ingest again. LightRAG's `global` mode, lexical prefilters and some providers are gone; see the [migration guide](../migration.md).
- Automated embedding and `$rerank` depend on the MongoDB deployment. The library reports what is missing and never switches methods silently, as 0008 decided.
