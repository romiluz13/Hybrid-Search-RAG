# Working on HybridRAG

A small Python library, CLI, API and MCP server for hybrid search, knowledge bases and agent memory on MongoDB. Read `docs/how-it-works.md` before you change ingest or search, and `docs/adr/` before you undo a decision.

## Commands

```bash
uv sync
uv run ruff check src tests evals && uv run ruff format src tests evals
uv run ty check src
uv run pytest -n 4 -m "not voyage and not llm"   # needs MongoDB with Search on port 27018
```

Start that MongoDB with `hybridrag up`, or set `HYBRIDRAG_TEST_URI`.

## Map

| File | Holds |
|---|---|
| `rag.py` | The public class. Everything else is behind it |
| `store.py` | Collections and search indexes |
| `ingest.py` | Versioned writes, leases, repair |
| `search.py`, `filters.py` | Pipelines and the filter language |
| `graph.py`, `answer.py`, `llm.py` | Relations, answers and agent, model adapters |
| `api.py`, `web/index.html`, `mcp_server.py`, `cli.py` | Surfaces |

## Rules

- Test behaviour through `HybridRAG`, HTTP, MCP or the CLI, against a real MongoDB. Never mock the database. Fake only the embedding model or the language model.
- Every read of the knowledge base goes through `filters.Where`, in the index and again in `search.visible()`. A new read path needs a test that a second tenant sees nothing.
- `ready` means both indexes were asked and answered. Do not report success on assumption.
- An ingest can die between any two calls. Read the top of `ingest.py` before you change it, and test the crash.
- Never switch methods silently. If the server lacks a feature, raise an error that says what to do.
- `$vectorSearch` takes MongoDB operators, `$search` takes its own. Write a caller's filter once in `filters.py`; do not build either by hand.
- MongoDB and the SDKs change quickly. Check the current documentation and the installed version, not memory.
