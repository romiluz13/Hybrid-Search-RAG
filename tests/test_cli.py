import json

import pytest
from conftest import failing
from pymongo.asynchronous.collection import AsyncCollection
from scripted import ScriptedLLM
from typer.testing import CliRunner

from hybridrag import cli, evaluate

run = CliRunner().invoke


@pytest.fixture
def env(monkeypatch, tmp_path, base_rag, rag):
    """The CLI against the test database, with the same fake embedder."""
    from conftest import WordEmbedder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda: type(base_rag)(
            rag.settings.model_copy(update={"workspace": rag.workspace}), embedder=WordEmbedder()
        ),
    )
    return tmp_path


async def invoke(*args):
    import asyncio

    return await asyncio.to_thread(run, cli.app, list(args))


async def test_ingest_search_and_eval(env):
    (env / "a.md").write_text("The Zephyr pump.")
    (env / "b.md").write_text("The Boreal fan.")
    done = await invoke("ingest", ".", "--meta", "year=2026", "--meta", "category=manual")
    assert done.exit_code == 0 and "2 ready" in done.output
    found = await invoke("search", "Zephyr", "--json", "--filter", '{"year": 2026}')
    assert json.loads(found.output)[0]["source"] == "a.md"
    (env / "q.jsonl").write_text(
        '{"query": "Zephyr pump", "relevant": ["a.md"]}\n{"query": "Boreal fan", "relevant": ["b.md"]}\n'
    )
    scores = await invoke("eval", "q.jsonl", "--json")
    assert json.loads(scores.output)["hybrid"] == {
        "recall": 1.0,
        "ndcg": 1.0,
        "mrr": 1.0,
        "questions": 2,
    }


async def test_failures_exit_with_a_reason_and_no_traceback(env):
    (env / "bad.pdf").write_bytes(b"junk")
    failed = await invoke("ingest", "bad.pdf")
    assert failed.exit_code == 1 and "bad.pdf" in failed.output
    missing = await invoke("search", "x", "--filter", '{"colour": 1}')
    assert (
        missing.exit_code == 1 and "colour" in missing.output and "Traceback" not in missing.output
    )
    assert (await invoke("ask", "x", "--filter", "not json")).exit_code != 0


async def test_doctor_reports_and_exits_zero_when_healthy(env):
    result = await invoke("doctor")
    assert result.exit_code == 0, result.output
    assert "MongoDB" in result.output and "READY" in result.output


@pytest.mark.parametrize(
    "code, labels, said",
    [(449, ["SystemOverloadedError"], "overloaded"), (13, [], "injected")],
    ids=["overloaded", "not allowed"],
)
async def test_a_refusal_is_not_blamed_on_a_stopped_server(env, monkeypatch, code, labels, said):
    monkeypatch.setattr(AsyncCollection, "list_search_indexes", failing(code, *labels))
    failed = await invoke("search", "x")
    assert failed.exit_code == 1 and said in failed.output
    assert "Is it running" not in failed.output


@pytest.mark.parametrize(
    "relevant", ['{"a.md": "2"}', '{"a.md": null}', '{"a.md": 0}', "{}", "[]", '"a.md"', "5"]
)
def test_a_question_that_no_source_can_answer_is_refused(relevant, tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(f'{{"query": "q", "relevant": {relevant}}}\n')
    with pytest.raises(ValueError, match="relevant source"):
        evaluate.load(questions)


def test_metrics_match_a_worked_example():
    # Relevant: a and d. Found: b, a, c. DCG = 1/log2(3) = 0.6309; ideal = 1 + 0.6309.
    scores = evaluate.score(["b", "a", "c"], {"a", "d"}, k=3)
    assert scores == pytest.approx({"recall": 0.5, "ndcg": 0.38685, "mrr": 0.5}, abs=1e-4)


async def test_up_with_a_mistyped_uri_does_not_print_the_password(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MONGODB_URI", "mongo://bob:hunter2@host/")
    result = await invoke("up")
    assert result.exit_code == 1 and "MONGODB_URI" in result.output
    assert "hunter2" not in result.output and result.exception.__class__ is SystemExit


async def test_ask_prints_the_checked_answer_and_always_its_sources(env, monkeypatch):
    connect = cli.connect
    (env / "a.md").write_text("The Zephyr pump.")
    await invoke("ingest", "a.md")
    for said, shown in (("Prime it [1][9].", "Prime it [1]."), ("No idea.", "No idea.")):
        monkeypatch.setattr(cli, "connect", lambda said=said: connect().with_llm(ScriptedLLM(said)))
        result = await invoke("ask", "Zephyr?")
        assert result.exit_code == 0, result.output
        assert shown in result.output and "[9]." not in result.output
        assert "a.md" in result.output
