# HybridRAG

**Hybrid search, knowledge bases and agent memory on MongoDB, in one small Python package.**

[![CI](https://github.com/romiluz13/Hybrid-Search-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/romiluz13/Hybrid-Search-RAG/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mongodb-hybridrag)](https://pypi.org/project/mongodb-hybridrag/)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)

Your text, vectors, graph, conversations and memories live in one database. MongoDB creates the embeddings, merges the searches and walks the graph. Your code never copies data between stores.

**Follow the build:** [X](https://x.com/romiluz01) · [Instagram, in Hebrew](https://www.instagram.com/agentic.eng/)

**Also by me:** [Memongo](https://github.com/romiluz13/Memongo) (long-term memory for AI agents in one MongoDB) · [agent_with_memory](https://github.com/romiluz13/agent_with_memory) (memory for LangChain agents that users can see, correct and delete) · [jevmory](https://github.com/romiluz13/jevmory) (coding-agent memory made of verbatim quotes, plus an audit of your memory file)

## Quick start

You need Python 3.12 or later, Docker, and a Voyage AI key from Atlas or [voyageai.com](https://www.voyageai.com).

```bash
pip install mongodb-hybridrag
export VOYAGE_API_KEY=...

mkdir docs && printf '# VPN errors\n\n## KX-4480\n\nThe account is locked after five failed sign-ins. Wait 30 minutes.\n' > docs/vpn-errors.md

hybridrag up               # MongoDB 9 with Search, and the indexes
hybridrag ingest docs/     # Markdown, text, HTML, PDF
hybridrag search "KX-4480"
```

```text
1. vpn-errors.md (VPN errors > KX-4480)  text #1, vector #1
   VPN errors > KX-4480 The account is locked after five failed sign-ins. Wait 30 minutes.
```

A new Voyage key without a payment method allows [3 requests a minute](https://www.mongodb.com/docs/voyageai/api-reference/overview). These commands use exactly 3: one embeds the file, one checks that it can be found, one searches. If the next search says "rate limit exceeded", wait a minute. For a folder of documents, add a payment method first.

Add a model to get answers. Use Claude with `ANTHROPIC_API_KEY`, or any OpenAI-compatible endpoint, including a local one:

```bash
ollama pull lfm3:1.7b
export LLM_PROVIDER=openai OPENAI_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=lfm3:1.7b

hybridrag ask "My account is locked. What now?"
hybridrag serve            # REST API and web page on http://127.0.0.1:8000
```

![The web page: an answer with highlighted citations next to its sources](docs/page.png)

## In Python

```python
import asyncio
from hybridrag import HybridRAG

async def main():
    async with HybridRAG() as rag:
        await rag.ingest("docs/", metadata={"team": "platform"})

        hits = await rag.search("locked account", filter={"team": "platform"})
        answer = await rag.ask("My account is locked. What now?")
        answer = await rag.agent("Which error locks an account, and for how long?")

        acme = rag.scoped(tenant="acme")        # reads and writes only what belongs to acme
        await acme.remember("Prefers metric units", user="dana")

asyncio.run(main())
```

Name the fields you filter on once: put `FILTER_FIELDS=team,tenant` in `.env` and run `hybridrag setup`. Every program that uses this database needs the same value.

## For your agent

```bash
claude mcp add hybridrag -- hybridrag mcp
```

Settings come from the environment or from `.env` in the folder where the agent starts. A base URL in that file, such as `VOYAGE_BASE_URL`, is used only [together with its key](docs/guide.md#settings). Start the agent only in folders you trust: their `.env` can still choose the database.

Any MCP client can search the knowledge base, read around a passage, follow relations and recall memories. It can only read, unless you start it with `--allow-writes ./knowledge`.

## What you can rely on

- **An ingest is done when it can be found.** `ready` means both search indexes returned every chunk. Readers see the old version or the new one, never a mix, even if the process dies half way.
- **A tenant stays a tenant.** The scope is applied inside vector search, text search and every step of a graph walk, then once more on the live documents.
- **Citations point at real sources.** The code checks each one in the finished answer, removes those the model invented and tells you.
- **Nothing is swapped behind your back.** If your server lacks a feature, you get an error that says what to do. An answer names the model that wrote it.

The first three are tested against a real MongoDB 9.0.9 on every change.

## Measured

nDCG@10 on MongoDB 9.0.9 with automated `voyage-4-large` embeddings. Higher is better.

| Questions | Words | Vectors | Hybrid (default) |
|---|---|---|---|
| Exact names, 300 over the Python reference | 0.817 | 0.986 | **0.995** |
| Scientific claims, SciFact | 0.685 | **0.815** | 0.813 |

Hybrid search helps most when people look up exact names. On natural questions a strong embedding model does the work, and hybrid costs you almost nothing. Vector search is approximate, so the same run can differ by 0.003. Reproduce this with [`evals/benchmark.py`](evals/benchmark.py), or run `hybridrag eval` on your own questions.

Health questions from NFCorpus are no longer in this table. NFCorpus grades its relevant documents 1 or 2, and the benchmark of 1.0.0 counted every one as 1, so the figures we published were not the nDCG that BEIR reports. We have not measured them again yet.

## Read more

- [Guide](docs/guide.md): features, settings, REST API and production
- [How it works](docs/how-it-works.md): the design and the reasons
- [Moving from 0.4.0](docs/migration.md): 1.0 is a rewrite, and you ingest again
- [Contributing](CONTRIBUTING.md) and [changes](CHANGELOG.md)

Automated embedding depends on your MongoDB deployment. With `EMBEDDING=client` you need only Search, Vector Search and `$rankFusion`: MongoDB 8.0 or later on Atlas, or 8.2 or later if you run it yourself. We test on 9.0.9 with Python 3.12 and 3.14. Not tested yet: the Claude API, native `$rerank` and other features that need an Atlas cluster, and scanned PDFs through Docling.

[Apache 2.0](LICENSE)
