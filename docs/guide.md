# Guide

- [Ingest](#ingest)
- [Search](#search)
- [Filters](#filters)
- [Tenants](#tenants)
- [Answers and the agent](#answers-and-the-agent)
- [The graph](#the-graph)
- [Memory](#memory)
- [REST API](#rest-api)
- [MCP server](#mcp-server)
- [Measure your own search quality](#measure-your-own-search-quality)
- [Settings](#settings)
- [Run it in production](#run-it-in-production)

## Ingest

```python
results = await rag.ingest("docs/", metadata={"team": "platform"})
result = await rag.ingest_text("Any text or Markdown.", source="notes/today")
```

`source` names a document. Ingesting the same source again replaces it, and unchanged content is skipped. Each result has a status:

| Status | Meaning |
|---|---|
| `ready` | Both search indexes can find every chunk. This was checked, not assumed |
| `unchanged` | Same content, metadata and settings as before |
| `indexing` | Stored, but not searchable within `READY_TIMEOUT` seconds. The previous version stays visible. `hybridrag doctor` completes it later |
| `busy` | Another process is ingesting this source |
| `failed` | See `error`. The previous version stays visible |

A source is named by its path inside the folder you ingest, or by its file name if you ingest one file. To keep names stable, say where they start: `rag.ingest("docs/api/keys.md", base="docs")`, or `--base docs` on the command line. Files of other types in a folder are skipped without a message. Files you remove from disk stay in the knowledge base until you delete them.

```python
await rag.documents()              # id, source, title, status, chunks, metadata
await rag.delete("api/keys.md")    # or delete(id=...) when tenants share a name
await rag.read(hit.chunk_id)       # a passage with its neighbours
```

With automated embeddings, each check for new content is an embedding request, so the library asks the text index first and the vector index rarely: after 3 seconds, then after 6, 18 and every 30. If the Voyage rate limit is reached meanwhile, it keeps waiting until `READY_TIMEOUT`. A search does not wait: it fails with "rate limit exceeded". A key without a payment method allows [3 requests a minute](https://www.mongodb.com/docs/voyageai/api-reference/overview).

One document can have at most 10,000 chunks. A changed file or changed metadata makes a new version with its own chunks, which are embedded again. Relations of text that did not change are kept.

Built in: Markdown, text, HTML, and PDFs with a text layer. Install `mongodb-hybridrag[docling]` for scans, Word, PowerPoint and Excel.

## Search

```python
hits = await rag.search("rotate an API key", k=5, mode="hybrid")
```

| Mode | Finds | Use it for |
|---|---|---|
| `hybrid` | Meaning and words, merged by MongoDB with `$rankFusion` | The default |
| `vector` | Meaning | Questions in natural language |
| `text` | Words, with BM25 | Exact identifiers and codes |
| `graph` | Hybrid results plus passages connected to them through named things | Questions that span documents. Needs `graph=True` at ingest |

Each hit has `ranks`, the place each method gave it, so you can see why it is there. With `rerank="native"` you get the place after reranking instead.

Options: `fusion="score"` merges with `$scoreFusion`, which needs MongoDB 8.3 or later. `vector_weight` sets the balance. `rerank="api"` reorders the candidates with `rerank-3`. `rerank="native"` uses MongoDB's [`$rerank`](https://www.mongodb.com/docs/manual/reference/operator/aggregation/rerank/) stage. It needs Atlas with MongoDB 9.0 or later, a dedicated cluster (M10 or larger) for `rerank-3`, and Native Reranking switched on in the project settings. We could not test it on Atlas. It does not combine with `graph`. If native reranking is not available you get an error, never a silent change of method.

## Filters

Declare the metadata fields you filter on, then run `hybridrag setup`:

```
FILTER_FIELDS=team,year
```

```python
await rag.search("budget", filter={"year": {"$gte": 2025}, "team": {"$in": ["finance", "legal"]}})
```

Operators: `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or`. Filters run inside both search indexes, so a narrow filter still returns full results. An undeclared field raises an error that names it.

## Tenants

```python
acme = rag.scoped(tenant="acme")
await acme.ingest("contracts/")
await acme.ask("When does the lease end?")
```

A scoped view adds its fields to every read, stamps them on every write, and makes them part of each document's identity. This covers search, the graph, the agent's tools, memory and history. The field must be in `FILTER_FIELDS`. Create the scope from your own sign-in, not from user input. An empty value is refused.

A document belongs to the scope that wrote it. Two tenants can both have a `handbook.md`, and an unscoped view sees both. So always write a tenant's documents through the same scope: an unscoped `ingest(..., metadata={"tenant": "acme"})` makes a separate document. If its metadata lists several tenants, all of them can read it and only an unscoped view can delete it.

`rag.scoped(workspace="staging")` separates whole knowledge bases inside one database.

## Answers and the agent

```python
answer = await rag.ask("How do I rotate a key?")
answer.text, answer.citations, answer.sources, answer.removed_citations
```

The model may only cite numbered sources. The code checks each citation, removes any that points at nothing, and reports it in `removed_citations`. Text in code blocks is left alone. This proves that a cited source exists and was given to the model. It does not prove that the source supports the sentence.

`rag.agent(...)` lets the model choose its own searches, read around a passage and follow the graph, for at most `max_steps` rounds. Its tools only read. `answer.steps` lists what it did.

`rag.stream(...)` and `rag.stream_agent(...)` yield text, then one `Answer`. The streamed text is raw; only the `Answer` has been checked. Pass `session="any-id"` to continue a conversation and `user="any-id"` to use what you remembered about someone.

Models: Claude (`claude-sonnet-5-6` unless you set `LLM_MODEL`), or any OpenAI-compatible endpoint. If keys for both are set, Claude is used; `LLM_PROVIDER=openai` changes that. `answer.model` says which model replied. If a Claude safety check declines a request, the API can retry it on another Claude model, and you see that here.

For your own client, pass an object with the two methods of `hybridrag.llm.LLM`.

## The graph

```python
await rag.ingest("docs/", graph=True)
await rag.neighbors("Payments API")
await rag.search("what breaks if Lyra is down?", mode="graph")
```

`neighbors` walks up to 3 steps. With `graph=True` a model reads each new chunk once and extracts relations such as "Orion depends on Lyra". Searches walk them with `$graphLookup`. This costs one model call per new chunk, and quality depends on the model, so try it on your own questions first.

## Memory

```python
await rag.remember("Prefers metric units", user="dana")
await rag.recall("units", user="dana")
```

A memory can be recalled as soon as `remember` returns. `forget(memory.id, user="dana")` deletes one, and `history(session)` returns a conversation. `MESSAGE_TTL_DAYS` deletes old conversation messages.

## REST API

`hybridrag serve` starts it on http://127.0.0.1:8000, with a web page at `/`.

| Call | Does |
|---|---|
| `POST /api/search` | `{"query", "mode", "k", "filter", "fusion"}`, returns hits |
| `POST /api/ask` | `{"question", "session", "user", "mode", "filter"}`, or `"agent": true` without mode and filter. Streams `text` events, then `answer` or `error` |
| `GET /api/documents` | Lists the first 1,000 documents by name |
| `POST /api/documents` | Uploads `files`, with optional JSON `metadata` |
| `DELETE /api/documents` | Deletes one document, by `?source=` or `?id=` |
| `GET /api/health` | 200 when every index can be queried, otherwise 503 with the reason. Needs the key too, if you set one |

Uploads are limited to 100 MB per call, other requests to 1 MB. A search returns at most 50 hits.

A 503 with `Retry-After` means MongoDB is overloaded and refused the request. The driver has already retried what is safe to retry, so wait before you send it again. An upload says so in the `error` of each file it could not store. If the overload cuts an upload short, sending the same file again can answer `busy` for up to a minute.

Without a key, the API only answers to this machine and refuses to start on a public address. Set `HYBRIDRAG_API_KEY` for one key, or bind keys to tenants:

```
HYBRIDRAG_API_KEYS={"key-for-acme": {"tenant": "acme"}, "key-for-globex": {"tenant": "globex"}}
```

Behind a proxy on the same machine, always set a key: to the API, the proxy looks like a local caller.

Send it as `Authorization: Bearer <key>`. `session` and `user` are names, not secrets: everyone who holds the same key can use them.

## MCP server

```bash
claude mcp add hybridrag -- hybridrag mcp
```

It gives an agent `search`, `read_chunk`, `graph_neighbors`, `list_documents` and `recall`. All of them only read. `list_documents` shows the first 200. `hybridrag mcp --allow-writes ./knowledge` adds `ingest`, which reads only that folder, and also `delete_document` and `remember`, which can change anything in the workspace.

## Measure your own search quality

Write one question per line with the sources that answer it, then compare modes:

```json
{"query": "how long is annual leave", "relevant": ["annual-leave.md"]}
```

```bash
hybridrag eval questions.jsonl
```

If one source answers better than another, give each a grade instead: `"relevant": {"annual-leave.md": 2, "faq.md": 1}`. nDCG then counts the grades, as BEIR does, and grade 0 means not relevant.

Thirty real questions tell you more than any public benchmark.

## Settings

Read from the environment or `.env`. Run `hybridrag setup` after changing one marked with *.

| Setting | Default | |
|---|---|---|
| `MONGODB_URI` | the local database of `hybridrag up` | TLS, timeouts and other connection options go in this address |
| `MONGODB_DATABASE` | `hybridrag` | |
| `WORKSPACE` | `default` | |
| `EMBEDDING` * | `auto` | `auto`: MongoDB creates embeddings. `client`: this library does |
| `EMBEDDING_MODEL` * | `voyage-4-large`, or `voyage-context-4` for `client` | |
| `VOYAGE_API_KEY` | | Needed for `client` embeddings, `rerank="api"` and `hybridrag up` |
| `VOYAGE_BASE_URL` | chosen from the key | |
| `FILTER_FIELDS` * | | Metadata fields you can filter on |
| `TEXT_ANALYZER` * | `lucene.english` | Use `lucene.standard` for other languages |
| `VECTOR_WEIGHT` | `0.9` | Balance of hybrid search |
| `RERANK`, `RERANK_MODEL` | `off`, `rerank-3` | `off`, `api` or `native` |
| `LLM_PROVIDER`, `LLM_MODEL` | chosen from the keys | `anthropic` or `openai` |
| `LLM_REASONING_EFFORT` | | Passed to OpenAI-compatible endpoints |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | | |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | |
| `GRAPH` | `false` | Extract relations on every ingest |
| `CHUNK_CHARS` | `2000` | Largest passage in characters, without its heading. At most 30,000, so automated embedding almost never has to cut one |
| `READY_TIMEOUT` | `120` | Seconds to wait until new content is searchable |
| `MESSAGE_TTL_DAYS` * | | Delete conversation messages after this many days |
| `HYBRIDRAG_API_KEY`, `HYBRIDRAG_API_KEYS` | | See [REST API](#rest-api) |

The `.env` that is read is the one in the current folder. It can choose the database and the workspace, so start HybridRAG only in folders you trust. Two things in it are limited, to keep your keys away from addresses you did not choose:

- `VOYAGE_BASE_URL`, `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` are used only together with their key in the same file. Put both in `.env`, or both in the environment. The address of a local model without a key works too, except for Claude. Next to a base URL, write the other settings out instead of using `${NAME}`.
- `MONGODB_URI` needs no key next to it. It can be written out, or be one reference to a variable that holds the whole address, such as `${ATLAS_URI}`. A variable inside a longer address is refused.

Otherwise you get an error that says what to change. A file you name in code, `Settings(_env_file=...)`, has none of these limits.

If you switch to `client` embeddings or change their model, run `hybridrag setup` and ingest your documents again. Until then they are listed as `outdated`, and vectors of two models are never compared. The Voyage models are used with 1,024 dimensions. For anything else, pass your own `Embedder`: `HybridRAG(embedder=...)`. Its vectors can have any length. The library scales them to length 1, so only their direction counts.

## Run it in production

- **Database.** Use an Atlas cluster and set `MONGODB_URI`. The library needs three search indexes. Automated embedding depends on your cluster; if `hybridrag setup` reports that it is missing, set `EMBEDDING=client`. On M10 and larger it also needs [storage auto-scaling](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/).
- **Role.** The built-in `readWrite` role on this one database covers all the library does:

  | Task | Privilege actions |
  |---|---|
  | Ingest, delete, memory | `find`, `insert`, `update`, `remove`, `listSearchIndexes` |
  | Search and answers | `find`, `listSearchIndexes`, and `insert` to save a conversation |
  | `hybridrag setup` | `find`, `insert`, `update`, `createCollection`, `createIndex`, `dropIndex`, `listCollections`, `listIndexes`, `createSearchIndexes`, `updateSearchIndex`, `dropSearchIndex`, `listSearchIndexes` |

  [All of them are part of `readWrite`](https://www.mongodb.com/docs/manual/reference/built-in-roles/#mongodb-authrole-readWrite).
- **Setup.** Run `hybridrag setup` once per deployment. The library never creates indexes on its own.
- **Interrupted ingests.** `hybridrag doctor` checks the indexes, completes ingests that were cut off and removes what cannot be completed. It works on one `WORKSPACE`, so run it once for each. It exits with 1 when something needs attention.
- **Tracing.** The library writes OpenTelemetry spans named `hybridrag.search`, `hybridrag.ingest` and `hybridrag.answer`. They hold counts and modes, never your text. Configure an exporter in your application to see them.
- **Containers.** `docker compose up --build` starts MongoDB, the indexes and the API, with the settings in `.env`. It needs `VOYAGE_API_KEY` and `HYBRIDRAG_API_KEY` there. Inside a container `127.0.0.1` is the container itself, so a model on your own machine needs another address in `OPENAI_BASE_URL`. The local database image is meant for development and tests, not production.
