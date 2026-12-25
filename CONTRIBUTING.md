# Contributing

Bug reports, questions and pull requests are welcome.

## Set up

You need [uv](https://docs.astral.sh/uv/) and Docker.

```bash
git clone https://github.com/romiluz13/Hybrid-Search-RAG
cd Hybrid-Search-RAG
uv sync
docker run -d --name hybridrag-test -p 127.0.0.1:27019:27017 mongodb/mongodb-atlas-local:9.0.9
export HYBRIDRAG_TEST_URI="mongodb://127.0.0.1:27019/?directConnection=true"
uv run pytest -n 4 -m "not voyage and not llm"
```

These tests need no keys. The others call real models:

```bash
VOYAGE_API_KEY=... uv run pytest -m voyage     # the container needs the same key: -e VOYAGE_API_KEY
LLM_TEST_BASE_URL=http://127.0.0.1:11434 uv run pytest -m llm     # Ollama with lfm3:1.7b
```

## Pull requests

- Write a failing test first, then the change.
- Run the checks in [AGENTS.md](AGENTS.md). CI runs the same ones, and pull requests from forks need no secrets.
- For a new feature, open an issue first. Small is a goal of this project.

Report security problems privately, as [SECURITY.md](SECURITY.md) describes.
