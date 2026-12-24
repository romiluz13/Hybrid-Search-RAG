import json

import httpx
import pytest
from scripted import ScriptedLLM

from hybridrag.api import create_app
from hybridrag.types import ConfigError


def client(rag, base="http://127.0.0.1:8000", **settings):
    app = create_app(rag, rag.settings.model_copy(update=settings))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


def events(body: str) -> list[tuple[str, object]]:
    return [
        (
            part.split("\n")[0].removeprefix("event: "),
            json.loads(part.split("\n")[1].removeprefix("data: ")),
        )
        for part in body.strip().split("\n\n")
    ]


async def test_upload_search_ask_and_delete(rag):
    async with client(rag.with_llm(ScriptedLLM("Prime it [1][5]."))) as http:
        files = [
            ("files", ("pump.md", b"# Pump\n\nPrime the Zephyr pump.")),
            ("files", ("x.pdf", b"junk")),
        ]
        uploaded = {
            r["source"]: r["status"]
            for r in (await http.post("/api/documents", files=files)).json()
        }
        assert uploaded == {"pump.md": "ready", "x.pdf": "failed"}
        hits = (await http.post("/api/search", json={"query": "Zephyr pump"})).json()
        assert hits[0]["source"] == "pump.md" and "vector" in hits[0]["ranks"]
        reply = await http.post("/api/ask", json={"question": "Zephyr pump?"})
        assert reply.headers["content-type"].startswith("text/event-stream")
        *texts, (kind, answer) = events(reply.text)
        assert {k for k, _ in texts} == {"text"} and kind == "answer"
        assert (answer["text"], answer["removed_citations"]) == ("Prime it [1].", [5])
        assert [d["source"] for d in (await http.get("/api/documents")).json()] == ["pump.md"]
        assert (
            await http.delete("/api/documents", params={"source": "pump.md"})
        ).status_code == 200
        assert (
            await http.delete("/api/documents", params={"source": "pump.md"})
        ).status_code == 404


async def test_mistakes_come_back_as_readable_errors(rag):
    async with client(rag) as http:
        bad = await http.post("/api/search", json={"query": "x", "filter": {"colour": "red"}})
        assert bad.status_code == 400 and "colour" in bad.json()["error"]
        assert (await http.post("/api/search", json={"query": " "})).status_code == 400
        await rag.ingest_text("Prime the pump.", source="p")
        assert (
            events((await http.post("/api/ask", json={"question": "pump?"})).text)[-1][0] == "error"
        )


async def test_without_a_key_only_this_machine_may_call(rag):
    with pytest.raises(ConfigError, match="HYBRIDRAG_API_KEY"):
        create_app(rag, rag.settings, host="0.0.0.0")
    async with client(rag, base="http://evil.example") as http:
        assert (await http.get("/api/documents")).status_code == 403
    async with client(rag) as http:
        assert (
            await http.get("/api/documents", headers={"Origin": "http://evil.example"})
        ).status_code == 403
        assert (
            await http.get("/api/documents", headers={"Origin": "http://127.0.0.1:8000"})
        ).status_code == 200


async def test_a_key_is_required_once_configured(rag):
    async with client(rag, hybridrag_api_key="s3cret", base="http://kb.example") as http:
        assert (await http.get("/api/documents")).status_code == 401
        assert (
            await http.get("/api/documents", headers={"Authorization": "Bearer nope"})
        ).status_code == 401
        assert (
            await http.get("/api/documents", headers={"Authorization": "Bearer s3cret"})
        ).status_code == 200


async def test_a_key_can_be_bound_to_a_tenant(rag):
    await rag.scoped(tenant="a").ingest_text("Budget of a.", source="a.md")
    await rag.scoped(tenant="b").ingest_text("Budget of b.", source="b.md")
    keys = json.dumps({"key-a": {"tenant": "a"}, "key-b": {"tenant": "b"}})
    async with client(rag, hybridrag_api_keys=keys, base="http://kb.example") as http:
        a = {"Authorization": "Bearer key-a"}
        assert [d["source"] for d in (await http.get("/api/documents", headers=a)).json()] == [
            "a.md"
        ]
        found = await http.post("/api/search", json={"query": "budget"}, headers=a)
        assert {h["source"] for h in found.json()} == {"a.md"}
        found = await http.post(
            "/api/search", json={"query": "budget", "filter": {"tenant": "b"}}, headers=a
        )
        assert found.json() == []
        assert (
            await http.delete("/api/documents", params={"source": "b.md"}, headers=a)
        ).status_code == 404


async def test_the_page_is_served_and_locked_down(rag):
    async with client(rag) as http:
        page = await http.get("/")
        assert page.status_code == 200 and "<title>" in page.text
        assert "innerHTML" not in page.text
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert (await http.get("/api/health")).json()["ready"] is True
