"""ASGI entry point. Run with uvicorn app.main:app."""

import json
import os
import threading
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .models import Encoder, Generator
from .search import MemoryIndex, Retriever, corpus, read_index
from .service import Answer, Desk, GenerationError, Question


def init_desk(stack, backend):
    articles = corpus()
    vectors = read_index(articles)
    if backend == "postgres":
        from .database import postgres_index

        index = stack.enter_context(postgres_index(articles, vectors))
    elif backend == "memory":
        index = MemoryIndex(vectors)
    else:
        raise ValueError("INDEX_BACKEND must be memory or postgres")
    path = Path(os.environ.get("MODEL_DIR", "weights"))
    if os.environ.get("VERCEL") and not path.is_dir():
        from scripts.download_models import fetch_all

        path = Path("/tmp/maildesk-weights")
        fetch_all(path)
    return Desk(Retriever(articles, Encoder(path), index), Generator(path))


def create_app(backend=None, engine=None):
    backend = backend or os.environ.get(
        "INDEX_BACKEND", "memory" if os.environ.get("VERCEL") else "postgres"
    )
    stack = ExitStack()
    lock = threading.Lock()
    capacity = threading.BoundedSemaphore(2)

    def get_desk():
        nonlocal engine
        with lock:
            if engine is None:
                try:
                    engine = init_desk(stack, backend)
                except Exception:
                    stack.close()
                    raise
        return engine

    @asynccontextmanager
    async def lifespan(_):
        nonlocal engine
        try:
            yield
        finally:
            stack.close()
            engine = None

    app = FastAPI(
        title="Maildesk",
        version="1.1.0",
        lifespan=lifespan,
        description="Independent English-language Q&A demo based on public USPS guidance. Ask general questions only. Omit personal information and tracking numbers.",
    )
    app.mount(
        "/assets",
        StaticFiles(directory=Path(__file__).with_name("assets")),
        name="assets",
    )

    @app.middleware("http")
    async def request_metrics(request: Request, call_next):
        started = perf_counter()
        rid = uuid4().hex
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdigit() or len(size) > 8 or int(size) > 4096:
                return JSONResponse(
                    {"detail": "Send up to 4096 bytes with Content-Length."},
                    status_code=413,
                )
        response = await call_next(request)
        elapsed = round((perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = rid
        response.headers["Server-Timing"] = f"app;dur={elapsed}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.method == "POST":
            response.headers["Cache-Control"] = "no-store"
            print(
                json.dumps(
                    dict(
                        request_id=rid,
                        status=response.status_code,
                        elapsed_ms=elapsed,
                        method=getattr(request.state, "method", None),
                        backend=backend,
                    )
                ),
                flush=True,
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        return JSONResponse(
            {
                "detail": "Send a JSON object with one question field (4 to 400 characters)."
            },
            status_code=422,
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        return Path(__file__).with_name("index.html").read_text(encoding="utf-8")

    @app.get("/benchmark")
    def benchmark():
        """Published synthetic evaluations, including mismatches for replay."""
        directory = Path(__file__).resolve().parents[1] / "evaluation"
        rerank = json.loads((directory / "rerank_results.json").read_text())
        reports = {}
        for filename in ("results.json", "challenge_results.json"):
            report = json.loads((directory / filename).read_text())
            summary = report["summary"]
            key = summary["split"]
            reports[key] = {
                "summary": summary,
                "reranked_hits": rerank[key]["reranked_hits"],
                "cases": [
                    {
                        field: row[field]
                        for field in ("question", "expected", "citation")
                    }
                    for row in report["results"]
                ],
            }
        return {"titles": {a.id: a.title for a in corpus()}, "reports": reports}

    @app.get("/health")
    def health():
        """Readiness probe including a live cosine lookup."""
        try:
            search = get_desk().search
            search.index.scores(search.encoder.embed(["mail forwarding"])[0])
            return {"status": "ok", "index": backend, "articles": len(search.articles)}
        except Exception as exc:
            print(
                json.dumps({"event": "not_ready", "error": type(exc).__name__}),
                flush=True,
            )
            raise HTTPException(503, "Index or models unavailable") from exc

    @app.post(
        "/answer",
        response_model=Answer,
        responses={
            413: {
                "description": "Request exceeds 4096 bytes or lacks a content length"
            },
            429: {"description": "Inference workers are busy"},
            503: {"description": "Service unavailable"},
        },
    )
    def answer(
        payload: Question,
        request: Request,
        explain: bool = Query(
            False,
            description="Include ranked passages, score components and generator use.",
        ),
    ):
        """Return a cited passage or explain why this request was declined."""
        if not capacity.acquire(blocking=False):
            raise HTTPException(
                429, "Busy. Retry shortly.", headers={"Retry-After": "3"}
            )
        try:
            result = get_desk().answer(payload.question, explain=explain)
            request.state.method = result.method
            return result
        except GenerationError as exc:
            raise HTTPException(503, "Answer generation unavailable") from exc
        except Exception as exc:
            print(
                json.dumps({"event": "inference_failed", "error": type(exc).__name__}),
                flush=True,
            )
            raise HTTPException(503, "Search unavailable") from exc
        finally:
            capacity.release()

    return app


app = create_app()
