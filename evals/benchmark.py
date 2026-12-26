"""Reproduce the retrieval numbers in the README.

    uv run python evals/benchmark.py python-reference
    uv run python evals/benchmark.py scifact --data path/to/scifact --weights 0.5 0.9

`python-reference` is made on the spot from the docstrings of the running Python: each question names one
function or class exactly, the way people look up identifiers. The README used Python 3.13.18, and other versions
differ slightly. The others are BEIR datasets, downloaded from
https://github.com/beir-cellar/beir, where questions are natural sentences.

Every run ingests into a database of its own and drops it at the end, so it embeds the whole corpus again.
"""

import argparse
import asyncio
import csv
import importlib
import inspect
import json
import platform
import random
import sys
import uuid
from pathlib import Path

from hybridrag import HybridRAG, Settings
from hybridrag.evaluate import evaluate
from hybridrag.ingest import Item, digest

QUESTIONS = ("what does {} do", "{} parameters", "when should I use {}", "{}")


def python_reference():
    documents = {}
    for name in sorted(sys.stdlib_module_names):
        if name.startswith("_") or name in ("antigravity", "this", "idlelib", "turtledemo", "test"):
            continue
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        for member, value in inspect.getmembers(
            module, lambda v: inspect.isroutine(v) or inspect.isclass(v)
        ):
            doc = inspect.getdoc(value) or ""
            if (
                not member.startswith("_")
                and getattr(value, "__module__", None) == name
                and len(doc) > 80
            ):
                documents[f"{name}.{member}"] = f"# {name}.{member}\n\n{doc}"
    names = random.Random(7).sample(sorted(documents), 300)
    return documents, [
        {"query": QUESTIONS[i % 4].format(n), "relevant": [n]} for i, n in enumerate(names)
    ]


def beir(folder: Path):
    lines = (json.loads(line) for line in (folder / "corpus.jsonl").open())
    documents = {d["_id"]: f"# {d['title']}\n\n{d['text']}" for d in lines}
    texts = {q["_id"]: q["text"] for q in map(json.loads, (folder / "queries.jsonl").open())}
    relevant: dict[str, dict[str, int]] = {}
    for row in csv.DictReader((folder / "qrels" / "test.tsv").open(), delimiter="\t"):
        if (grade := int(row["score"])) > 0:
            relevant.setdefault(row["query-id"], {})[row["corpus-id"]] = grade
    return documents, [{"query": texts[q], "relevant": r} for q, r in relevant.items()]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=float, nargs="*", default=[Settings().vector_weight])
    args = parser.parse_args()
    if (args.dataset == "python-reference") == bool(args.data):
        parser.error("name python-reference, or another dataset with --data")
    documents, questions = beir(args.data) if args.data else python_reference()
    # Its own database: nothing that an earlier or a parallel run ingested can be found. Atlas free and Flex
    # clusters allow 38 bytes in a database name.
    database = f"benchmark_{args.dataset.replace('-', '_')[:19]}_{uuid.uuid4().hex[:8]}"
    settings = Settings(mongodb_database=database, ready_timeout=600)
    async with HybridRAG(settings) as rag:
        try:
            await rag.ensure_indexes()
            results = await rag._ingest(
                [Item(source=s, text=t) for s, t in documents.items()], False
            )
            assert all(r.status in ("ready", "unchanged") for r in results), [
                r for r in results if r.error
            ][:3]
            report = await evaluate(rag, questions, ("vector", "text"))
            for weight in args.weights:
                report[f"hybrid {weight}"] = (
                    await evaluate(rag, questions, ("hybrid",), vector_weight=weight)
                )["hybrid"]
            version = (await rag.db.client.server_info())["version"]
            # Printed before the database is dropped, so a failed drop cannot lose a paid run.
            print(
                f"{args.dataset}: {len(documents)} documents, {len(questions)} questions, MongoDB {version}, {settings.model}, Python {platform.python_version()}"
            )
            print(
                f"  database {database}, corpus and questions {digest(documents, questions)[:12]}"
            )
            for name, s in report.items():
                print(
                    f"  {name:<11} recall@10 {s['recall']:.3f}  nDCG@10 {s['ndcg']:.3f}  MRR@10 {s['mrr']:.3f}"
                )
        finally:
            await rag.db.client.drop_database(database)


if __name__ == "__main__":
    asyncio.run(main())
