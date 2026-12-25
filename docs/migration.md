# Moving from 0.4.0 to 1.0

1.0 replaces the bundled LightRAG engine with a small core. The Python API, most settings and the database layout changed. Nothing is converted in place: you ingest your documents again into a new database.

Check [what was removed](#removed) first. If you depend on something with no replacement, stay on 0.4.0, which gets no more security fixes.

The [command line](#command-line) and the [REST API](#rest-api) changed too.

## Steps

1. Keep your 0.4.0 environment and database as they are. They are your way back.
2. Create a new virtual environment with Python 3.12 or later and install `mongodb-hybridrag>=1.0.0rc1`.
3. Set `MONGODB_DATABASE` to a **new name**. The default, `hybridrag`, is the same as in 0.4.0, so set it even if you never did before.
4. Rename your settings (table below). 1.0 silently ignores names it does not know, so an old name has no effect and raises no error.
5. Create the indexes and ingest your original files again:

```python
import asyncio

from hybridrag import HybridRAG


async def main():
    async with HybridRAG() as rag:
        await rag.ensure_indexes()
        for result in await rag.ingest("docs/"):
            print(result.source, result.status, result.error or "")
        for hit in await rag.search("a question you know the answer to"):
            print(hit.source, hit.score)


asyncio.run(main())
```

6. Change your code (table below), compare answers with 0.4.0, then switch over.

Notes:

- You need MongoDB with Search: Atlas or a local deployment that includes it.
- By default MongoDB creates the embeddings (`EMBEDDING=auto`). To create them in the library, set `EMBEDDING=client` and `VOYAGE_API_KEY`.
- `hybridrag setup` and `ensure_indexes()` refuse a database that holds 0.x collections.
- A source is named by its path relative to the folder you pass to `ingest()`. Ingesting the same name again replaces it, also when it comes from another folder.
- `.docx`, `.pptx` and `.xlsx` need the extra: `mongodb-hybridrag[docling]`.

## Settings

| 0.4.0 | 1.0 |
|---|---|
| `MONGODB_URI` | `MONGODB_URI` (unchanged) |
| `MONGODB_DATABASE` | `MONGODB_DATABASE` (use a new name) |
| `MONGODB_WORKSPACE` | `WORKSPACE` (now a field on each record, not a collection prefix) |
| `FILTERABLE_METADATA_FIELDS`, for example `{"metadata.year": "number"}` | `FILTER_FIELDS=year,category` (no prefix, no types; `objectId` and `uuid` filters are gone, so store those as text). Nothing is declared by default; 0.4.0 declared `category` and `year` |
| `VECTOR_EMBEDDING_BACKEND=automated` or `client` | `EMBEDDING=auto` or `client` |
| `AUTOMATED_EMBEDDING_MODEL`, `VOYAGE_EMBEDDING_MODEL`, `VOYAGE_CONTEXT_MODEL` | `EMBEDDING_MODEL` |
| `VOYAGE_API_KEY`, `VOYAGE_BASE_URL` | unchanged |
| `VOYAGE_RERANK_MODEL` | `RERANK_MODEL` (default `rerank-3`) |
| `ENABLE_RERANK` (on by default) | `RERANK=off`, `api` or `native` (off by default) |
| `LLM_PROVIDER=anthropic` or `openai` | `LLM_PROVIDER` (optional; picked from the keys you set) |
| `ANTHROPIC_MODEL`, `OPENAI_MODEL` | `LLM_MODEL` |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` | unchanged |
| `LLM_PROVIDER=grove`, `GROVE_API_KEY`, `GROVE_BASE_URL`, `GROVE_MODEL` | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL` |

## Code

| 0.4.0 | 1.0 |
|---|---|
| `create_hybridrag()`, `initialize()` | `HybridRAG()` in `async with`; `ensure_indexes()` once per database |
| `get_settings()` | `Settings()`, passed as `HybridRAG(settings)` |
| `insert(documents, ids, file_paths, metadata)` | `ingest_text(text, source=..., metadata=...)`, one document per call |
| `ingest_files(folder)`, `ingest_file(path)` | `ingest(path)`. JSON, YAML, CSV and the old Office formats are skipped: convert them to text and use `ingest_text` |
| `ingest_url(url)`, `ingest_website(url)` | fetch the page yourself, then `ingest_text()` |
| `delete_document(doc_id)` | `delete(source)` |
| `query(q)` | `ask(q)`; returns an `Answer` (`text`, `sources`, `citations`), not a string |
| `query(q, stream=True)`, `stream_query(q)` | `stream(q)`; yields text, then one `Answer` |
| `query_with_sources(q)` | `ask(q)` |
| `query_data(q)`, `query(q, only_context=True)` | `search(q)`; returns `Hit` objects |
| `query_with_memory(q, session_id)` | `ask(q, session=session_id)` |
| `create_conversation_session()` | not needed; pass any string as `session` |
| `get_conversation_history(session_id)` | `history(session_id)` |
| `top_k`, `chunk_top_k`, `rerank_top_k` | `k` |
| `filter_config=...` | `filter={"year": {"$gte": 2024}}`. Operators: `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or` |
| `fusion_strategy="rank"` or `"score"` | `fusion="rank"` or `"score"`, weight with `vector_weight` |
| `rerank_strategy="external"` or `"native"` | `rerank="api"` or `"native"` |
| `retrieval_security_context` | `rag.scoped(tenant="acme")`; `tenant` must be in `FILTER_FIELDS` |
| `list_search_indexes()` | `rag.store.index_states()` |
| `plan_search_indexes()`, `apply_search_index_plans()`, `wait_for_search_indexes()` | `ensure_indexes()` |
| `VoyageEmbedder` | built in; for your own, pass `HybridRAG(embedder=...)` (see `Embedder`) |
| `ConversationMemory` | `history()` for messages; `remember()`, `recall()`, `forget()` for facts about a user |

### Query modes

The word `hybrid` changed meaning. In 0.4.0 it was a knowledge graph mode. In 1.0 it is vector plus text search.

| 0.4.0 `mode` | 1.0 |
|---|---|
| `naive` | `mode="hybrid"` (default), or `"vector"` or `"text"` |
| `mix` (the 0.4.0 default), `hybrid` | `mode="graph"`, after `ingest(..., graph=True)`. Not the same algorithm, so compare results |
| `local` | `mode="graph"`, or `neighbors(name)` |
| `global` | no equivalent; stay on 0.4.0 |
| `bypass` | call your LLM directly |

## Command line

Run `hybridrag --help` for all commands.

| 0.4.0 | 1.0 |
|---|---|
| `hybridrag query "..."` | `hybridrag ask "..."`, or `hybridrag search "..."` for passages |
| `hybridrag chat` | `hybridrag ask "..." --session my-chat` |
| `hybridrag ingest <path>` | the same, always with subfolders. Relations are only extracted with `--graph` |
| `hybridrag ingest-url` | fetch the page yourself, then `hybridrag ingest` |
| `hybridrag init` | copy `.env.example` to `.env`, then `hybridrag up` or `hybridrag setup` |
| `hybridrag status`, `hybridrag index list` | `hybridrag doctor` |
| `hybridrag index create` | `hybridrag setup` |
| `hybridrag benchmark` | `hybridrag eval` |

## REST API

| 0.4.0 | 1.0 |
|---|---|
| `X-API-Key: <key>` | `Authorization: Bearer <key>` |
| `/v1/query`, `/v1/query/stream` | `POST /api/ask`, or `POST /api/search` for passages |
| `/v1/ingest`, `/v1/documents/{id}` | `POST` and `DELETE /api/documents` |
| `/health`, `/ready` | `GET /api/health` |
| `/v1/query/explain`, `/v1/search-indexes` | gone. Each hit has `ranks`, and `hybridrag doctor` shows the indexes |

## Removed

| Removed | What to do instead |
|---|---|
| `global` graph mode, entity and relation descriptions | stay on 0.4.0 |
| Lexical prefilters: `TextFilter`, `FuzzyFilter`, `PhraseFilter`, `WildcardFilter`, `GeoFilter`, `QueryStringFilter` | use the filters above on declared fields; otherwise stay on 0.4.0 |
| Gemini as a built-in provider (`GEMINI_API_KEY`) | use an OpenAI-compatible endpoint, or pass your own `HybridRAG(llm=...)` |
| `OPENAI_EXTRA_HEADERS` | pass your own `llm=` |
| `system_prompt`, `response_type`, `create_system_prompt`, `detect_query_type` | stay on 0.4.0 |
| `vector_search_mode="exact"` | stay on 0.4.0 |
| `select_rerank_instruction` and rerank instructions | stay on 0.4.0 |
| `EntityBoostingReranker`, `ImplicitExpander` | stay on 0.4.0 |
| `rollback_search_index_plans`, `verify_index_sync`, `explain_query`, `compile_query_plan` | stay on 0.4.0 |
| `clear_conversation(session_id)` | delete that session's records from `rag.db["messages"]` |
| `TAVILY_API_KEY` web crawling | crawl with your own tool, then `ingest_text()` |
| Audio transcription during ingestion | transcribe first, then `ingest_text()` |
| `RAGEvaluator`, `run_evaluation` (RAGAS answer metrics) | `hybridrag eval` measures search quality. For answer metrics, run your own tool over `ask()` |
| The Ollama-compatible server and the Chainlit chat | the web page of `hybridrag serve`, or the MCP server |
| Langfuse (`LANGFUSE_*`) | the library emits OpenTelemetry spans; configure your own exporter |
