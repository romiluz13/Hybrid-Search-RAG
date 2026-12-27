# Changelog

All notable changes to HybridRAG will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.2] - 2026-12-27

### Changed

- The package, the license and the contact details name Rom Iluz, who wrote this project, and no longer MongoDB. Report a vulnerability or a conduct problem privately through the repository's Security tab.

## [1.1.1] - 2026-12-27

### Changed

- Base URLs in the `.env` of the current folder are used only together with the key in the same file, and the settings next to them must be written out, without `${NAME}`. With a key from the environment or from code, you get an error that says what to move. See Upgrading.
- `MONGODB_URI` in that file works as before, with a key from anywhere. Only a variable inside a longer address is refused. One reference to the whole address, such as `${ATLAS_URI}`, is fine.
- With automated embeddings, `ingest` and `remember` check for new content after 3 seconds instead of at once, and then rarely, because each check is an embedding request.
- A document that contains only headings is ingested. Before, it failed with "no text found".

### Fixed

- A heading with no text under it was in no chunk, and a heading was cut after 200 characters. That text could not be found, and nothing said so.
- Neighbouring cells of an HTML table, and some other HTML elements, were joined into one word, so an exact search for a code in a table missed it.
- With a Voyage key that allows 3 requests a minute, waiting for the first ingest used them up and the ingest failed. Reaching the limit while waiting now means "not ready yet". With `EMBEDDING=client`, `remember` no longer embeds the text again at each check.
- A custom `Embedder` whose vectors do not have length 1 got wrong ranks. The library scales them now.
- HTML: `<pre>` keeps its lines, and the last words of a file that ends without a closing tag are kept.
- Markdown: a code block ends only at its own fence, and a line that starts with inline code opens none. A byte order mark no longer hides the first heading.
- `search(vector_weight=...)` outside 0 to 1 is refused with a reason.
- The README said that MongoDB 8.0 is enough everywhere. If you run MongoDB yourself, you need 8.2 or later.

### Upgrading

- Ingest your sources again to get the text that was missing. Files whose chunks did not change are not embedded again and say `unchanged`. The others are embedded once more, which costs what their first ingest did.
- If an error names a base URL and a key, put both in `.env` or both in the environment. If it says that `MONGODB_URI` has a variable mixed in, write the address out, or keep all of it in one variable.
- Only if your own `Embedder` returns vectors that do not have length 1: ingest again, which embeds those documents once more. For memories, run `db.memories.updateMany({}, {$unset: {vectors: ""}})` in `mongosh`, in your HybridRAG database, then `await rag.ensure_indexes()`. Until that finishes, `recall` can miss memories.

## [1.1.0] - 2026-12-27

### Added

- `hybridrag eval` and `evaluate` accept grades: `"relevant": {"a.md": 2, "b.md": 1}`. A grade of 0 means not relevant.

### Changed

- The agent stops with the error when MongoDB refuses a search because it is overloaded. Before, the model got the error as text and could answer without the search.
- The REST API answers a request that fails on overload with 503 and `Retry-After: 10`, except `/api/ask`: its stream has started by then, so it sends an `error` event. The command line and the MCP server say that the database is overloaded. An ingest says it in the result of each file it could not store. *(Corrected in 1.1.1: the exception was missing.)*

### Fixed

- The benchmark counted every relevant document as 1 in nDCG. NFCorpus grades them 1 or 2, so the NFCorpus figures published with 1.0.0 were wrong. They are removed from the README until they are measured again. SciFact and the Python reference have one grade and are not affected.
- The benchmark reused one database per dataset, so documents you had removed stayed searchable. Each run now ingests into its own database and drops it, so it embeds the corpus again.
- An overloaded MongoDB, or a role that may not list search indexes, was reported as "this MongoDB has no Search". You now get the real error.
- The command line no longer asks whether MongoDB is running when the server itself answered with an error.
- `hybridrag eval` refuses a line whose `relevant` is a single string instead of a list. Before, it was scored letter by letter.
- With `EMBEDDING=client`, switching to client embeddings or changing their model made `hybridrag setup` send memories of different users and workspaces to the context model as one document, so each vector was shaped by the others. No text was shown to anyone. Each memory is now embedded alone, with one model call each.

### Upgrading

Only if, on 1.0.0, you switched from `EMBEDDING=auto` to `client` or changed the client embedding model, and you had memories by then: embed them again. In `mongosh`, in your HybridRAG database, run `db.memories.updateMany({}, {$unset: {vectors: ""}})`, then `hybridrag setup`. Until setup finishes, `recall` can miss memories.

## [1.0.0] - 2026-12-25

A rewrite on MongoDB 9. Read the [migration guide](docs/migration.md) before you upgrade: the API changed and documents must be ingested again.

### Added

- Automated embeddings, `$rankFusion`, `$scoreFusion` and filtered `$graphLookup`, tested on MongoDB 9.0.9.
- Ingests that replace a document in one step, and report `ready` only when both indexes can find it.
- One filter language for every search mode, and scoped views that limit reads and writes to a tenant.
- Answers whose citations are checked in code, an agent with read-only tools, and long-term memory.
- An MCP server, a web page, `hybridrag up`, `hybridrag doctor` and `hybridrag eval`.
- API keys bound to tenants. Without a key the API only answers to its own machine.

### Changed

- Python 3.12 or later.
- `hybrid` now means vector plus text search. It was a graph mode in 0.4.0.
- Reranking is off by default, and results are merged by `$rankFusion` instead of `$scoreFusion`. `fusion="score", vector_weight=0.6, rerank="api"` comes closest to 0.4.0.

### Removed

- The bundled LightRAG engine and what depended on it. The migration guide lists the main capabilities and their replacements.

### Fixed

- Re-ingesting a changed file left the old text searchable, and a deleted document could come back.

## [0.4.0] - 2026-08-19

### Added
- Comprehensive cookbook documentation (8 recipes)
- Production deployment guide with scaling strategies
- Public metadata ingestion, typed filters, configured dual-index mappings, and server-owned retrieval constraints
- Native reranking with preserved fusion and rerank scores
- Exact vector execution, flat/HNSW index planning, quantization, explicit readiness waiting, and rollback
- Optional MongoDB Automated Embedding for chunk retrieval
- Redacted server explanations and multi-storage search-index inventory
- Explicit text-search index planning, application, and rollback
- Schema-validation desired-versus-effective diagnostics

### Changed

- Score fusion is now the default; rank fusion requires explicit selection.
- Native reranking is the default when reranking is enabled; external reranking requires explicit selection.
- Capability support is determined by execution, not numeric server-version gates.
- Low-level hybrid execution helpers are no longer exported from the package root; use `HybridRAG` query methods for the supported retrieval contract.

### Security

- Retrieval now fails closed instead of dropping filters or substituting rank, manual RRF, vector-only retrieval, or empty context.
- Query cache identity includes caller filters, server constraints, fusion strategy, vector mode, and native or external reranker identity.
- Constrained queries skip unscoped implicit entity expansion.
- Constrained KG retrieval fails closed until graph evidence carries matching provenance.
- HTTP diagnostics require configured operator authentication and sensitive filters are redacted from parameter logs.
- UUID and date filter values now use stable BSON representations.
- HTTP principals resolve to trusted mandatory tenant predicates, and streaming errors no longer expose backend exception text.

## [0.3.0] - 2025-01-20

### Added
- **MongoDB 8.2 Lexical Prefilters** - Full support for `$search.vectorSearch` with Atlas Search operators
  - `TextFilter` - Text matching with optional fuzzy
  - `FuzzyFilter` - Typo-tolerant search (maxEdits, prefixLength)
  - `PhraseFilter` - Exact phrase matching with slop
  - `WildcardFilter` - Pattern matching (`*`, `?`)
  - `GeoFilter` - Geospatial filtering (within, near, intersects)
  - `QueryStringFilter` - Full Lucene query syntax
- `LexicalPrefilterConfig` dataclass for configuring prefilters
- `build_lexical_prefilters()` - Build compound filter from config
- `build_search_vector_search_stage()` - Complete $search stage builder
- ADR-0006 documenting lexical prefilters architecture decision
- Voyage AI `voyage-4-large` embedding model support (1024 dimensions)
- Voyage AI `rerank-2.5` reranking model support

### Changed
- Default embedding model upgraded to `voyage-4-large`
- Default reranking model upgraded to `rerank-2.5`
- Improved numCandidates calculation (20x limit for optimal recall)

### Fixed
- Score field consistency across different MongoDB operators
- Fallback chain for clusters without $rankFusion support

## [0.2.0] - 2025-01-10

### Added
- **Native $rankFusion Support** - MongoDB 8.2 weighted hybrid search
  - `hybrid_search_with_rank_fusion()` - Primary hybrid search function
  - `vector_search_with_lexical_prefilters()` - Vector + prefilters
  - `manual_hybrid_search_with_rrf()` - Fallback RRF implementation
  - `reciprocal_rank_fusion()` - Score calculation utility
- **$scoreFusion Support** - Score-based fusion alternative
- `MongoDBHybridSearchConfig` - Comprehensive configuration dataclass
- `SearchResult` Pydantic model for type-safe results
- Three filter system architecture:
  - `VectorSearchFilterConfig` - MQL filters for $vectorSearch
  - `AtlasSearchFilterConfig` - Atlas Search filters
  - `LexicalPrefilterConfig` - Lexical prefilters (MongoDB 8.2+)
- ADR-0005 documenting filter builder systems
- Graceful fallback chain: $rankFusion -> manual RRF -> vector-only

### Changed
- Refactored hybrid search to use native MongoDB operators
- Improved error handling with detailed logging
- Better type hints throughout enhancements module

## [0.1.0] - 2025-01-01

### Added
- **Core HybridRAG Framework**
  - `HybridRAG` class - Main entry point
  - `create_hybridrag()` - Factory function
  - Async/await throughout
- **Conversation Memory**
  - `ConversationMemory` - MongoDB-backed session storage
  - `ConversationSession` - Session data model
  - Self-compaction via LLM summarization
  - Configurable history size and token limits
- **Document Ingestion**
  - PDF, Markdown, Text support
  - URL ingestion with Tavily
  - Automatic chunking with overlap
- **Knowledge Graph**
  - Entity extraction (SpaCy + LLM)
  - Relationship extraction
  - `$graphLookup` traversal
  - Entity boosting for reranking
- **Query Modes**
  - `mix` - Knowledge Graph + Vector + Keyword
  - `hybrid` - Vector + Keyword ($rankFusion)
  - `local` - Entity-focused retrieval
  - `global` - Community summaries
  - `naive` - Vector search only
- **Integrations**
  - Voyage AI embeddings (`voyage-3-large`)
  - Voyage AI reranking (`rerank-2`)
  - Anthropic Claude (claude-3-5-sonnet)
  - OpenAI GPT-4
  - Google Gemini
  - Langfuse observability
- **CLI Application**
  - `hybridrag chat` - Interactive chat
  - `hybridrag ingest` - Document ingestion
  - `hybridrag query` - Single query
  - `hybridrag status` - System status
  - `hybridrag benchmark` - Performance testing
- **Web Interfaces**
  - Chainlit UI
  - FastAPI REST API
- **Documentation**
  - ADR-0001: MongoDB Single Database
  - ADR-0002: Voyage AI Embeddings
  - ADR-0003: Hybrid Search RRF
  - ADR-0004: Prompts Module Architecture
  - Installation and configuration guides
  - Jupyter notebooks (5)
  - Example scripts (8)

### Architecture Decisions
- Single MongoDB database (no sync between multiple stores)
- Voyage AI as primary embedding provider
- Reciprocal Rank Fusion for hybrid search
- Modular prompts system
- Filter builder pattern for query construction

---

## Version History Summary

| Version | Date | Highlights |
|---------|------|------------|
| 1.1.2 | 2026-12-27 | The author and the contact are Rom Iluz, not MongoDB |
| 1.1.1 | 2026-12-27 | No text lost while parsing, first ingest within a free key's limit, base URLs in `.env` need their key |
| 1.1.0 | 2026-12-27 | Honest errors on overload, memories embedded one by one, graded nDCG |
| 1.0.0 | 2026-12-25 | Rewrite on MongoDB 9: automated embeddings, versioned ingest, tenants, agent, memory, MCP |
| 0.4.0 | 2026-08-19 | Latest-first fusion, native reranking, typed filters, index lifecycle, Automated Embedding |
| 0.3.0 | 2025-01-20 | MongoDB 8.2 Lexical Prefilters, voyage-4-large |
| 0.2.0 | 2025-01-10 | Native $rankFusion, Three Filter Systems |
| 0.1.0 | 2025-01-01 | Initial release, Core RAG framework |

---

[Unreleased]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v1.1.2...HEAD
[1.1.2]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v0.4.0...v1.0.0
[0.4.0]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/romiluz13/Hybrid-Search-RAG/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/romiluz13/Hybrid-Search-RAG/releases/tag/v0.1.0
