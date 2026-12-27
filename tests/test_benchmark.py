"""The README numbers come from evals/benchmark.py. It runs here for real, with only the embedder faked."""

import functools
import importlib.util
import json
import math
import re
import sys
import uuid
from pathlib import Path

import pytest
from conftest import URI, WordEmbedder
from pymongo import AsyncMongoClient
from pymongo.errors import OperationFailure

from hybridrag import HybridRAG, evaluate

_spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).parents[1] / "evals" / "benchmark.py"
)
benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark)


def beir(folder, documents, question, judgments):
    """A folder laid out as the BEIR downloads are, with one question."""
    (folder / "qrels").mkdir(parents=True)
    (folder / "corpus.jsonl").write_text(
        "".join(
            json.dumps({"_id": i, "title": i, "text": text}) + "\n" for i, text in documents.items()
        )
    )
    (folder / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": question}) + "\n")
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        + "".join(f"q\t{i}\t{grade}\n" for i, grade in judgments.items())
    )
    return folder


def scores(report, mode):
    found = re.search(rf"{mode}\s+recall@10 ([\d.]+)\s+nDCG@10 ([\d.]+)", report)
    return float(found[1]), float(found[2])


@pytest.fixture
async def run(monkeypatch, capsys, tmp_path):
    """Runs the script as from the command line, under a dataset name no other test uses."""
    name = f"t{uuid.uuid4().hex[:6]}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MONGODB_URI", URI)
    monkeypatch.setattr(
        benchmark, "HybridRAG", functools.partial(HybridRAG, embedder=WordEmbedder())
    )

    async def run(folder):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", name, "--data", str(folder)])
        await benchmark.main()
        return capsys.readouterr().out

    async with AsyncMongoClient(URI) as client:

        async def databases():
            return [d for d in await client.list_database_names() if name in d]

        run.databases = databases
        yield run
        for left in await databases():
            await client.drop_database(left)


async def test_a_run_never_searches_what_an_earlier_run_ingested(run, tmp_path):
    both = beir(tmp_path / "a", {"x": "walrus", "y": "yeti"}, "yeti", {"y": 1})
    only_x = beir(tmp_path / "b", {"x": "walrus"}, "yeti", {"y": 1})
    first = await run(both)
    second = await run(only_x)
    assert scores(first, "text")[0] == 1.0
    assert scores(second, "text")[0] == 0.0  # y is not in this run's corpus
    assert scores(second, "vector")[0] == 0.0
    one, two = (re.search(r"database (\S+?),", out)[1] for out in (first, second))
    assert one != two
    assert await run.databases() == []  # each run removes the database it made


async def test_the_reported_ndcg_counts_the_grades(run, tmp_path):
    documents = {"low": "walrus", "high": "walrus seal otter penguin"}
    report = await run(beir(tmp_path / "graded", documents, "walrus", {"low": 1, "high": 3}))
    # The shorter document comes first. trec_eval: gain = grade, discount = log2(rank + 1).
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    for mode in ("vector", "text"):
        assert scores(report, mode) == (1.0, round(expected, 3)), mode


async def test_a_failed_cleanup_keeps_the_report(run, tmp_path, monkeypatch, capsys):
    """The run has paid for its embeddings by then, so its numbers are printed first."""

    async def refused(*_, **__):
        raise OperationFailure("not authorized to drop", 13)

    folder = beir(tmp_path / "a", {"x": "walrus"}, "walrus", {"x": 1})
    with monkeypatch.context() as broken:
        broken.setattr(AsyncMongoClient, "drop_database", refused)
        with pytest.raises(OperationFailure):
            await run(folder)
    assert scores(capsys.readouterr().out, "text")[0] == 1.0


def test_ndcg_uses_the_grade_as_the_gain():
    grades = {"a": 3, "b": 1, "c": 0}
    ideal = 3 + 1 / math.log2(3)
    assert evaluate.score(["a", "b", "c"], grades, k=10)["ndcg"] == pytest.approx(1.0)
    reversed_ = evaluate.score(["c", "b", "a"], grades, k=10)
    assert reversed_["ndcg"] == pytest.approx((1 / math.log2(3) + 3 / math.log2(4)) / ideal)
    # Grade 0 means judged and not relevant.
    missed = evaluate.score(["c", "b"], grades, k=10)
    assert (missed["recall"], missed["mrr"]) == (0.5, 0.5)
    # The best possible top 1 holds the highest grade.
    assert evaluate.score(["b"], grades, k=1)["ndcg"] == pytest.approx(1 / 3)


def test_a_question_with_no_relevant_grade_scores_nothing():
    assert evaluate.score(["a"], {"a": 0}, k=10) == {"recall": 0.0, "ndcg": 0.0, "mrr": 0.0}


def test_a_plain_list_scores_as_grade_one():
    ranking, names = ["b", "a", "c"], ["a", "d"]
    assert evaluate.score(ranking, set(names), k=3) == evaluate.score(
        ranking, dict.fromkeys(names, 1), k=3
    )
    assert evaluate.score(ranking, set(names), k=3)["ndcg"] == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )
