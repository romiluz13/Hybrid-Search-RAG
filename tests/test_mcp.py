import json

from mcp import Client
from pymongo.errors import OperationFailure

from hybridrag.mcp_server import create_server


def data(result):
    assert not result.is_error, result.content
    return [json.loads(c.text) for c in result.content]


async def test_an_agent_can_search_read_and_list(rag):
    await rag.ingest_text("The Zephyr pump must be primed.", source="pump.md")
    async with Client(create_server(rag)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"search", "read_chunk", "graph_neighbors", "list_documents", "recall"}
        assert all(t.annotations.read_only_hint for t in tools.values())
        found = await client.call_tool("search", {"query": "Zephyr"})
        hit = data(found)[0]
        hit = hit[0] if isinstance(hit, list) else hit
        assert hit["source"] == "pump.md"
        read = await client.call_tool("read_chunk", {"chunk_id": hit["chunk_id"]})
        assert "must be primed" in read.content[0].text
        assert "pump.md" in (await client.call_tool("list_documents", {})).content[0].text
        wrong = await client.call_tool("search", {"query": "x", "filter": {"colour": "red"}})
        assert wrong.is_error and "colour" in wrong.content[0].text


async def test_writes_are_opt_in_and_stay_inside_one_folder(rag, tmp_path):
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "ok.md").write_text("Inside the folder.")
    (tmp_path / "secret.md").write_text("Outside the folder.")
    (tmp_path / "kb" / "link.md").symlink_to(tmp_path / "secret.md")
    async with Client(create_server(rag, write_root=tmp_path / "kb")) as client:
        for path in ("../secret.md", str(tmp_path / "secret.md"), "link.md"):
            refused = await client.call_tool("ingest", {"path": path})
            assert refused.is_error and "outside" in refused.content[0].text
        assert not (await client.call_tool("ingest", {"path": "."})).is_error
        (tmp_path / "kb" / "sub").mkdir()
        (tmp_path / "kb" / "sub" / "x.md").write_text("Deeper.")
        assert not (await client.call_tool("ingest", {"path": "sub/x.md"})).is_error
        assert not (await client.call_tool("ingest", {"path": "."})).is_error
        assert {d.source for d in await rag.documents()} == {"ok.md", "sub/x.md"}
        assert not (
            await client.call_tool("remember", {"text": "Likes tea", "user": "dana"})
        ).is_error
        assert (
            "tea"
            in (await client.call_tool("recall", {"query": "tea", "user": "dana"})).content[0].text
        )
        assert not (await client.call_tool("delete_document", {"source": "ok.md"})).is_error
        await rag.delete("sub/x.md")
    assert await rag.documents() == []


async def test_an_agent_is_told_that_the_database_is_overloaded(rag, monkeypatch):
    async def shed(*_, **__):
        raise OperationFailure("shed", 449, {"errorLabels": ["SystemOverloadedError"]})

    monkeypatch.setattr(rag.store.chunks, "aggregate", shed)
    async with Client(create_server(rag)) as client:
        refused = await client.call_tool("search", {"query": "x"})
    assert refused.is_error and "overloaded" in refused.content[0].text
