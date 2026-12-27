"""The `hybridrag` command."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Generator
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from pydantic import ValidationError
from pymongo.errors import OperationFailure, PyMongoError

from . import evaluate, types
from .config import LOCAL_URI, Settings
from .rag import HybridRAG
from .store import OVERLOADED, overloaded
from .types import Answer, ConfigError, HybridRAGError

IMAGE = "mongodb/mongodb-atlas-local:9.0.9@sha256:db2837cf73c51510939b832edd4a6a78e0fec7c2395a08e10f2b3aa0b90ebab6"
CONTAINER = "hybridrag-mongodb"

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="Search, knowledge bases and memory on MongoDB.",
)

Mode = Annotated[types.Mode, typer.Option("--mode", "-m", help="hybrid, vector, text or graph")]
Filter = Annotated[
    str | None, typer.Option("--filter", "-f", help='JSON, such as \'{"year": {"$gte": 2025}}\'')
]
AsJson = Annotated[bool, typer.Option("--json", help="Print JSON")]


def connect() -> HybridRAG:
    return HybridRAG(Settings())


def _fail(message: str) -> typer.Exit:
    typer.secho(message, fg="red", err=True)
    return typer.Exit(1)


@contextlib.contextmanager
def _explained() -> Generator[None]:
    """Expected problems end the command with a sentence, not a traceback."""
    try:
        yield
    except ValidationError as error:
        fields = "; ".join(
            f"{'.'.join(map(str, e['loc'])).upper()}: {e['msg']}" for e in error.errors()
        )
        raise _fail(f"Check your settings. {fields}") from None
    except PyMongoError as error:
        if overloaded(error):
            raise _fail(f"MongoDB: {OVERLOADED}.") from None
        # An OperationFailure is an answer from the server, so starting one would not help.
        hint = "\nIs it running? `hybridrag up` starts a local one."
        if isinstance(error, OperationFailure):
            hint = ""
        raise _fail(f"MongoDB: {str(error)[:300]}{hint}") from None
    except (HybridRAGError, ValueError, OSError) as error:
        raise _fail(str(error)) from None
    except Exception as error:
        if type(error).__module__.partition(".")[0] not in ("anthropic", "openai", "httpx"):
            raise
        raise _fail(
            f"The model service failed: {type(error).__name__}: {str(error)[:300]}"
        ) from None


def _run(work: Callable[[HybridRAG], Awaitable[Any]]) -> Any:
    async def main() -> Any:
        async with connect() as rag:
            return await work(rag)

    with _explained():
        return asyncio.run(main())


def _json(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise typer.BadParameter(f"not valid JSON: {error}") from None
    if not isinstance(value, dict):
        raise typer.BadParameter("must be a JSON object")
    return value


def _value(raw: str) -> Any:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return value if isinstance(value, str | int | float | bool) else raw


@app.command()
def up() -> None:
    """Start a local MongoDB with Search and Vector Search in Docker, then create the indexes."""
    with _explained():
        settings = Settings()
    if settings.mongodb_uri.get_secret_value() != LOCAL_URI:
        raise _fail("MONGODB_URI points at another database. Use `hybridrag setup` for that one.")
    if not shutil.which("docker"):
        raise _fail(
            "Docker is not installed. Install it, or set MONGODB_URI to an Atlas cluster and run `hybridrag setup`."
        )
    if settings.voyage_api_key is None:
        raise _fail(
            "Set VOYAGE_API_KEY first. MongoDB uses it to create embeddings. Get one in Atlas under AI Models."
        )
    key = settings.voyage_api_key.get_secret_value()
    found = subprocess.run(
        ["docker", "inspect", "--format", "{{json .Config}}", CONTAINER],
        capture_output=True,
        text=True,
        check=False,
    )
    config = json.loads(found.stdout) if found.returncode == 0 else None
    if config and config["Image"] == IMAGE and f"VOYAGE_API_KEY={key}" in config["Env"]:
        command = ["docker", "start", CONTAINER]
    else:
        if subprocess.run(["docker", "pull", "--quiet", IMAGE], check=False).returncode:
            raise _fail("Docker could not download MongoDB. The message above says why.")
        if config:
            # Another key or MongoDB version: make the container again. The data is in the volumes.
            subprocess.run(["docker", "stop", CONTAINER], stdout=subprocess.DEVNULL, check=False)
            subprocess.run(["docker", "rm", CONTAINER], stdout=subprocess.DEVNULL, check=False)
        command = ["docker", "run", "--detach", "--name", CONTAINER, "--hostname", CONTAINER]
        command += ["--publish", "127.0.0.1:27018:27017", "--env", "VOYAGE_API_KEY"]
        for volume, target in (
            ("data", "/data/db"),
            ("config", "/data/configdb"),
            ("search", "/data/mongot"),
        ):
            command += ["--volume", f"{CONTAINER}-{volume}:{target}"]
        command.append(IMAGE)
    # The key travels in the environment, so it never shows in the process list.
    env = {**os.environ, "VOYAGE_API_KEY": key}
    if subprocess.run(command, env=env, stdout=subprocess.DEVNULL, check=False).returncode:
        raise _fail("Docker could not start the container. The message above says why.")
    typer.echo("Waiting for MongoDB...")

    async def ready(rag: HybridRAG) -> None:
        deadline = time.monotonic() + 120
        while True:
            try:
                await rag.db.command("ping")
                return await rag.ensure_indexes()
            except (PyMongoError, ConfigError) as error:
                if time.monotonic() > deadline:
                    raise ConfigError(f"MongoDB did not become ready: {error}") from error
                await asyncio.sleep(2)

    _run(ready)
    typer.secho("Ready. Try: hybridrag ingest <folder>", fg="green")


@app.command()
def setup() -> None:
    """Create or update the indexes, and wait until they are ready."""

    async def work(rag: HybridRAG) -> int:
        await rag.ensure_indexes()
        return sum(d.status == "outdated" for d in await rag.documents(limit=100_000))

    outdated = _run(work)
    typer.secho("Indexes are ready.", fg="green")
    if outdated:
        typer.echo(f"{outdated} documents were embedded by another model. Ingest them again.")


@app.command()
def ingest(
    path: Path,
    base: Annotated[
        Path | None,
        typer.Option(help="Name sources by their path inside this folder"),
    ] = None,
    meta: Annotated[
        list[str] | None, typer.Option("--meta", help="Metadata as name=value. Repeat for more.")
    ] = None,
    graph: Annotated[bool | None, typer.Option(help="Extract relations with the LLM")] = None,
) -> None:
    """Add a file or folder. Sources that were added before are replaced."""
    pairs = [item.partition("=") for item in meta or []]
    if any(not sep for _, sep, _ in pairs):
        raise typer.BadParameter("--meta needs name=value")
    results = _run(
        lambda rag: rag.ingest(
            path, base=base, metadata={k: _value(v) for k, _, v in pairs}, graph=graph
        )
    )
    for r in results:
        if r.error:
            typer.secho(f"{r.source}: {r.status}: {r.error}", fg="red", err=True)
    counts = Counter(r.status for r in results)
    typer.echo(
        ", ".join(f"{n} {status}" for status, n in counts.items()) or "No supported files found."
    )
    if not results or set(counts) - {"ready", "unchanged"}:
        raise typer.Exit(1)


@app.command()
def search(
    query: str,
    mode: Mode = "hybrid",
    k: Annotated[int, typer.Option("-k")] = 5,
    filter: Filter = None,
    as_json: AsJson = False,
) -> None:
    """Find passages."""
    where = _json(filter)
    hits = _run(lambda rag: rag.search(query, mode=mode, k=k, filter=where))
    if as_json:
        typer.echo(json.dumps([h.model_dump(mode="json") for h in hits], indent=2))
        return
    for n, hit in enumerate(hits, 1):
        ranks = ", ".join(f"{name} #{rank}" for name, rank in hit.ranks.items())
        typer.secho(
            f"{n}. {hit.source}" + (f" ({hit.heading})" if hit.heading else "") + f"  {ranks}",
            bold=True,
        )
        typer.echo("   " + " ".join(hit.text.split())[:300])
    if not hits:
        typer.echo("Nothing found.")


def _answer(ask: Callable[[HybridRAG], Awaitable[Answer]], as_json: bool) -> Answer:
    # Printed when complete, because citations can only be checked and removed then.
    if not as_json:
        typer.secho("Reading your documents...", dim=True, err=True)
    answer: Answer = _run(ask)
    if as_json:
        typer.echo(answer.model_dump_json(indent=2))
        return answer
    typer.echo(answer.text + "\n")
    cited = [s for s in answer.sources if s.number in answer.citations]
    if answer.sources and not cited:
        typer.echo("The answer cites none of these sources:")
    for source in cited or answer.sources:
        typer.echo(
            f"[{source.number}] {source.source}"
            + (f" ({source.heading})" if source.heading else "")
        )
    if answer.removed_citations:
        typer.secho(
            f"Removed citations to sources that do not exist: {answer.removed_citations}",
            fg="yellow",
            err=True,
        )
    return answer


@app.command()
def ask(
    question: str,
    mode: Mode = "hybrid",
    filter: Filter = None,
    session: Annotated[str | None, typer.Option(help="Continue a conversation")] = None,
    as_json: AsJson = False,
) -> None:
    """Answer a question from the knowledge base, with sources."""
    where = _json(filter)
    _answer(lambda rag: rag.ask(question, session=session, mode=mode, filter=where), as_json)


@app.command()
def agent(
    question: str,
    max_steps: Annotated[int, typer.Option(min=1, max=20)] = 6,
    session: Annotated[str | None, typer.Option(help="Continue a conversation")] = None,
    as_json: AsJson = False,
) -> None:
    """Let the model decide what to search and read before it answers."""
    answer = _answer(lambda rag: rag.agent(question, session=session, max_steps=max_steps), as_json)
    if not as_json and answer.steps:
        typer.echo("\nSearches the agent ran:")
        for step in answer.steps:
            typer.secho(f"{step['tool']} {json.dumps(step['arguments'])}", dim=True)


@app.command()
def doctor() -> None:
    """Check the database, the indexes and the settings, and clean up after interrupted ingests."""

    async def check(rag: HybridRAG) -> list[str]:
        problems, s = [], rag.settings
        version = (await rag.db.client.server_info())["version"]
        typer.echo(f"MongoDB {version}, database {s.mongodb_database}, workspace {s.workspace}")
        typer.echo(f"Embeddings: {s.embedding} ({s.model})")
        states = await rag.store.index_states()
        for name, state in states.items():
            typer.echo(
                f"Index {name}: {state['status']}"
                + (f" ({state['message']})" if state["message"] else "")
            )
            if not state["queryable"]:
                problems.append(f"{name} is {state['status']}. Run `hybridrag setup`.")
                if rag.store.auto and "vector" in name:
                    problems.append(
                        "If that fails because this server cannot create embeddings, set EMBEDDING=client and run it again."
                    )
        repaired = await rag.repair()
        documents = await rag.documents(limit=100_000)
        waiting = [d.source for d in documents if d.status != "ready"]
        typer.echo(f"Documents: {len(documents)}, interrupted ingests cleaned up: {repaired}")
        if waiting:
            problems.append(f"Ingest again: {', '.join(waiting[:10])}")
        try:
            typer.echo(
                f"LLM: {type(rag.llm).__name__}, {s.llm_model or 'default model'} (not called)"
            )
        except ConfigError as error:
            typer.echo(f"LLM: none ({error})")
        return problems

    if problems := _run(check):
        raise _fail("\n".join(problems))
    typer.secho("Everything works.", fg="green")


@app.command(name="eval")
def evaluate_command(
    questions: Path,
    k: Annotated[int, typer.Option("-k")] = 10,
    mode: Annotated[
        list[str] | None, typer.Option("--mode", "-m", help="Repeat to compare modes")
    ] = None,
    as_json: AsJson = False,
) -> None:
    """Measure search quality on your own questions (JSON lines with query and relevant)."""
    modes = cast(list[types.Mode], mode or ["vector", "text", "hybrid"])
    report = _run(lambda rag: evaluate.evaluate(rag, evaluate.load(questions), modes, k))
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    typer.echo(f"{'mode':<8} {'recall':>7} {'nDCG':>7} {'MRR':>7}   at {k}")
    for name, s in report.items():
        typer.echo(f"{name:<8} {s['recall']:>7.3f} {s['ndcg']:>7.3f} {s['mrr']:>7.3f}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the REST API and the web page."""
    import uvicorn

    from .api import create_app

    async def run(rag: HybridRAG) -> None:
        api = create_app(rag, host=host)
        await uvicorn.Server(uvicorn.Config(api, host=host, port=port, log_level="warning")).serve()

    typer.echo(f"http://{host}:{port}")
    _run(run)


@app.command()
def mcp(
    allow_writes: Annotated[
        Path | None,
        typer.Option(help="Allow ingest from this folder, and deleting and remembering anything"),
    ] = None,
) -> None:
    """Run the MCP server over stdio, for Claude Code, Cursor and other agents."""
    from .mcp_server import create_server

    _run(lambda rag: create_server(rag, allow_writes).run_stdio_async())
