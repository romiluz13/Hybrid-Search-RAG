import pytest
from scripted import ScriptedLLM

from hybridrag import Answer, ConfigError


async def fill(rag):
    await rag.ingest_text("The Zephyr pump must be primed for 40 seconds.", source="pump.md")
    await rag.ingest_text("The Boreal fan is quiet.", source="fan.md")


async def test_an_answer_carries_its_sources_and_checked_citations(rag):
    await fill(rag)
    llm = ScriptedLLM("Prime it for 40 seconds [1]. It is blue [7].")
    answer = await rag.with_llm(llm).ask("How long to prime the Zephyr pump?")
    assert answer.text == "Prime it for 40 seconds [1]. It is blue."
    assert (answer.citations, answer.removed_citations, answer.grounded) == ([1], [7], True)
    assert answer.sources[0].source == "pump.md"
    assert "40 seconds" in llm.seen[-1][1]


async def test_streaming_ends_with_the_checked_answer(rag):
    await fill(rag)
    events = [e async for e in rag.with_llm(ScriptedLLM("Yes [1][9].")).stream("Zephyr pump?")]
    assert "".join(e for e in events[:-1]).strip() == "Yes [1][9]."
    assert isinstance(events[-1], Answer)
    assert events[-1].text == "Yes [1]."


async def test_nothing_found_is_said_without_asking_the_model(rag):
    answer = await rag.with_llm(ScriptedLLM()).ask("anything?")
    assert not answer.grounded and answer.sources == []


async def test_asking_without_a_model_says_what_to_set(rag):
    await fill(rag)
    with pytest.raises(ConfigError, match="LLM"):
        await rag.ask("pump?")


async def test_a_session_remembers_the_conversation(rag):
    await fill(rag)
    llm = ScriptedLLM("40 seconds [1].", "Because of air [1].")
    rag = rag.with_llm(llm)
    await rag.ask("How long to prime the Zephyr pump?", session="s1")
    await rag.ask("Why?", session="s1")
    said = [text for role, text in llm.seen if role in ("user", "assistant")]
    assert any("How long to prime" in t for t in said[1:]) and "40 seconds [1]." in said
    assert [m["role"] for m in await rag.history("s1")] == ["user", "assistant"] * 2
    assert await rag.scoped(tenant="other").history("s1") == []


async def test_the_agent_searches_reads_and_answers_with_a_trace(rag):
    await fill(rag)
    llm = ScriptedLLM(
        [("search", {"query": "Zephyr pump"}), ("text_search", {"query": "Boreal"})],
        [("read_chunk", {"number": 1}), ("graph_neighbors", {"name": "Zephyr"})],
        "Prime for 40 seconds [1].",
    )
    answer = await rag.with_llm(llm).agent("How do I start the pump?")
    assert answer.citations == [1]
    assert answer.sources[0].source == "pump.md"
    assert [s["tool"] for s in answer.steps] == [
        "search",
        "text_search",
        "read_chunk",
        "graph_neighbors",
    ]


async def test_the_agent_survives_bad_tool_calls_and_stops_at_its_limit(rag):
    await fill(rag)
    llm = ScriptedLLM(
        [("drop_database", {}), ("search", {"wrong": 1}), ("read_chunk", {"number": 99})],
        [("search", {"query": "pump"})],
        "I could not find more [1].",
    )
    answer = await rag.with_llm(llm).agent("pump?", max_steps=2)
    assert answer.text.startswith("I could not")
    errors = [text for role, text in llm.seen if role == "tool"][:3]
    assert all(text.startswith("Error") for text in errors)


async def test_the_agent_cannot_leave_its_scope(rag):
    await rag.scoped(tenant="b").ingest_text("Secret of b: marzipan.", source="b.md")
    llm = ScriptedLLM(
        [("search", {"query": "marzipan"}), ("text_search", {"query": "marzipan"})], "Nothing."
    )
    answer = await rag.scoped(tenant="a").with_llm(llm).agent("What is the secret of b?")
    assert answer.sources == []
    assert not any("Secret of b" in text for role, text in llm.seen if role == "tool")
