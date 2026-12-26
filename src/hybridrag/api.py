"""REST API and the web page. Without an API key it only answers to this machine."""

import hmac
import json
import logging
import tempfile
from collections.abc import AsyncIterator
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import Settings
from .rag import HybridRAG
from .types import (
    Answer,
    ConfigError,
    Document,
    Fusion,
    Hit,
    HybridRAGError,
    IngestResult,
    Mode,
    NotReadyError,
)

LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_UPLOAD = 100_000_000
MAX_BODY = 1_000_000
OVERLOADED = "the database is overloaded and refused the request; try again in a moment"
# Seconds. The server names none, so this is the longest pause the driver takes between its own retries.
RETRY_AFTER = "10"
logger = logging.getLogger("hybridrag")
PAGE = Path(__file__).parent / "web" / "index.html"
PAGE_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
    "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class SearchRequest(BaseModel):
    query: str = Field(max_length=10_000)
    mode: Mode = "hybrid"
    k: int = Field(default=8, ge=1, le=50)
    filter: dict[str, Any] | None = None
    fusion: Fusion = "rank"


class AskRequest(BaseModel):
    question: str = Field(max_length=10_000)
    agent: bool = False
    session: str | None = Field(default=None, max_length=200)
    user: str | None = Field(default=None, max_length=200)
    mode: Mode | None = None
    filter: dict[str, Any] | None = None


def _overloaded(error: Exception) -> bool:
    """Whether MongoDB shed the request. The driver has already retried what is safe to retry."""
    return isinstance(error, PyMongoError) and error.has_error_label("SystemOverloadedError")


def _keys(settings: Settings) -> dict[str, dict[str, Any]]:
    keys: dict[str, dict[str, Any]] = {}
    if settings.hybridrag_api_keys:
        try:
            keys = json.loads(settings.hybridrag_api_keys.get_secret_value())
            valid = (
                isinstance(keys, dict)
                and bool(keys)
                and all(k and isinstance(v, dict) and v for k, v in keys.items())
            )
        except json.JSONDecodeError:
            valid = False
        if not valid:
            raise ConfigError('HYBRIDRAG_API_KEYS must be JSON like {"key": {"tenant": "acme"}}')
    if settings.hybridrag_api_key:
        keys[settings.hybridrag_api_key.get_secret_value()] = {}
    return keys


def _is_local(request: Request) -> bool:
    try:
        return request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        return False


class _Gate:
    """Decides who may call before any of the body is read, and stops bodies that are too large."""

    def __init__(self, app: ASGIApp, rag: HybridRAG, views: dict[str, HybridRAG]):
        self.app, self.rag, self.views = app, rag, views

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        request = Request(scope)
        try:
            view = self._view(request)
        except HTTPException as error:
            reply = JSONResponse({"error": error.detail}, error.status_code, headers=error.headers)
            return await reply(scope, receive, send)
        limit = MAX_UPLOAD if scope["path"] == "/api/documents" else MAX_BODY
        received = 0

        async def counted() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, f"too large: send at most {limit // 1_000_000} MB")
            return message

        scope.setdefault("state", {})["rag"] = view
        await self.app(scope, counted, send)

    def _view(self, request: Request) -> HybridRAG:
        if self.views:
            given = request.headers.get("authorization", "").removeprefix("Bearer ").encode()
            for key, view in self.views.items():
                if hmac.compare_digest(given, key.encode()):
                    return view
            raise HTTPException(
                401, "a valid API key is required", headers={"WWW-Authenticate": "Bearer"}
            )
        # No key: refuse other machines, other host names (DNS rebinding) and pages from other origins.
        origin = request.headers.get("origin")
        if (
            not _is_local(request)
            or request.url.hostname not in LOCAL
            or (origin and urlsplit(origin).netloc != request.headers.get("host"))
        ):
            raise HTTPException(403, "without an API key, only this machine may call the API")
        return self.rag


def _view(request: Request) -> HybridRAG:
    return request.state.rag


View = Annotated[HybridRAG, Depends(_view)]


def create_app(rag: HybridRAG, host: str = "127.0.0.1") -> FastAPI:
    keys = _keys(rag.settings)
    if not keys and host not in LOCAL:
        raise ConfigError("set HYBRIDRAG_API_KEY before you serve on a public address")
    app = FastAPI(title="HybridRAG", docs_url=None, redoc_url=None)
    app.add_middleware(
        _Gate, rag=rag, views={key: rag.scoped(**scope) for key, scope in keys.items()}
    )

    @app.exception_handler(HTTPException)
    async def refused(_: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse({"error": error.detail}, error.status_code, headers=error.headers)

    @app.exception_handler(PyMongoError)
    async def database(_: Request, error: PyMongoError) -> JSONResponse:
        logger.error("the database failed: %s", error)
        if _overloaded(error):
            return JSONResponse({"error": OVERLOADED}, 503, {"Retry-After": RETRY_AFTER})
        return JSONResponse({"error": f"the database failed ({type(error).__name__})"}, 503)

    @app.exception_handler(RequestValidationError)
    async def malformed(_: Request, error: RequestValidationError) -> JSONResponse:
        text = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in error.errors())
        return JSONResponse({"error": text}, 422)

    @app.exception_handler(HybridRAGError)
    async def expected(_: Request, error: HybridRAGError) -> JSONResponse:
        return JSONResponse(
            {"error": str(error)}, 503 if isinstance(error, NotReadyError | ConfigError) else 400
        )

    @app.exception_handler(ValueError)
    async def invalid(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"error": str(error)}, 400)

    @app.get("/", response_class=HTMLResponse)
    async def page() -> HTMLResponse:
        headers = {
            "Content-Security-Policy": PAGE_POLICY,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers=headers)

    @app.get("/api/health")
    async def health(rag: View) -> JSONResponse:
        states = await rag.store.index_states()
        ready = all(s["queryable"] for s in states.values())
        return JSONResponse({"ready": ready, "indexes": states}, 200 if ready else 503)

    @app.post("/api/search")
    async def search(body: SearchRequest, rag: View) -> list[Hit]:
        return await rag.search(
            body.query, mode=body.mode, k=body.k, filter=body.filter, fusion=body.fusion
        )

    @app.post("/api/ask")
    async def ask(body: AskRequest, rag: View) -> StreamingResponse:
        """Server-sent events: `text` while the answer is written, then `answer` with sources, or `error`."""
        if not body.question.strip():
            raise HTTPException(400, "the question is empty")
        about: dict[str, Any] = {"session": body.session, "user": body.user}
        if body.agent:
            if body.filter or body.mode:
                raise HTTPException(
                    400,
                    "the agent chooses its own searches and takes no mode or filter; "
                    "to limit what it sees, use an API key with a scope",
                )
            events = rag.stream_agent(body.question, **about)
        else:
            events = rag.stream(
                body.question, **about, mode=body.mode or "hybrid", filter=body.filter
            )

        async def send() -> AsyncIterator[str]:
            try:
                async for event in events:
                    if isinstance(event, Answer):
                        yield f"event: answer\ndata: {event.model_dump_json()}\n\n"
                    else:
                        yield f"event: text\ndata: {json.dumps(event)}\n\n"
            except (HybridRAGError, ValueError) as error:
                yield f"event: error\ndata: {json.dumps(str(error))}\n\n"
            except Exception as error:
                said = f"the answer failed ({type(error).__name__}); see the server log"
                if _overloaded(error):
                    said = OVERLOADED
                yield f"event: error\ndata: {json.dumps(said)}\n\n"
                raise

        return StreamingResponse(
            send(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/documents")
    async def documents(rag: View) -> list[Document]:
        return await rag.documents()

    @app.post("/api/documents")
    async def upload(
        rag: View,
        files: Annotated[list[UploadFile], File()],
        metadata: Annotated[str, Form()] = "{}",
    ) -> list[IngestResult]:
        values = json.loads(metadata)
        if not isinstance(values, dict):
            raise HTTPException(400, "metadata must be a JSON object")
        with tempfile.TemporaryDirectory() as folder:
            for file in files:
                name = Path((file.filename or "").replace("\\", "/")).name.lstrip(".")
                if not name:
                    raise HTTPException(400, "every file needs a name")
                if (Path(folder) / name).exists():
                    raise HTTPException(400, f"two files are named {name}; rename one")
                (Path(folder) / name).write_bytes(await file.read())
            return await rag.ingest(folder, metadata=values)

    @app.delete("/api/documents")
    async def delete(
        rag: View, source: str | None = None, id: str | None = None
    ) -> dict[str, str | None]:
        if not await rag.delete(source, id=id):
            raise HTTPException(404, f"there is no document {source or id}")
        return {"deleted": source or id}

    return app
