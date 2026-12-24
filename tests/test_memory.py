from scripted import ScriptedLLM


async def test_a_memory_can_be_recalled_as_soon_as_remember_returns(rag):
    await rag.remember("Prefers metric units", user="dana")
    await rag.remember("Allergic to peanuts", user="dana")
    assert (await rag.recall("which units", user="dana", k=1))[0].text == "Prefers metric units"


async def test_memories_belong_to_one_user_scope_and_workspace(rag):
    await rag.scoped(tenant="a").remember("Likes jazz", user="dana")
    assert await rag.scoped(tenant="a").recall("jazz", user="lee") == []
    assert await rag.scoped(tenant="b").recall("jazz", user="dana") == []
    assert await rag.recall("jazz", user="dana") == []
    assert len(await rag.scoped(tenant="a").recall("jazz", user="dana")) == 1


async def test_a_forgotten_memory_is_gone(rag):
    memory = await rag.remember("Likes jazz", user="dana")
    assert await rag.forget(memory.id, user="lee") is False
    assert await rag.forget(memory.id, user="dana") is True
    assert await rag.recall("jazz", user="dana") == []


async def test_answers_use_what_is_remembered_about_the_user(rag):
    await rag.ingest_text("The pump holds 3 litres.", source="pump.md")
    await rag.remember("Prefers metric units", user="dana")
    llm = ScriptedLLM("3 litres [1].")
    await rag.with_llm(llm).ask("pump units?", user="dana")
    assert "Prefers metric units" in llm.seen[-1][1]
