"""FastAPI service.

POST /ask            question -> cited answer (JSON, or SSE stream with {"stream": true})
POST /ingest         (re)ingest PDFs in data/pdfs, optionally downloading arXiv ids first (background job)
GET  /ingest/{job}   ingest job status
GET  /sources/{id}   a retrieved unit: figure/table image (PNG) or JSON chunk (?format=json)
GET  /papers         indexed papers
GET  /health         liveness + index + LLM backend status
GET  /metrics        Prometheus metrics
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from scholarlens.config import get_settings
from scholarlens.retrieve.retriever import Filters
from scholarlens.retrieve.store import IndexStore
from scholarlens.utils import get_logger

log = get_logger("api")
app = FastAPI(title="ScholarLens", version="0.1.0", description="Multimodal agentic RAG over research papers")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_jobs: dict[str, dict[str, Any]] = {}
_ingest_lock = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    session_id: str | None = None
    paper_ids: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    stream: bool = False


class IngestRequest(BaseModel):
    arxiv_ids: list[str] | None = Field(default=None, description="download these arXiv ids first")
    paper_ids: list[str] | None = Field(default=None, description="restrict to these PDFs in data/pdfs")
    use_llm: bool | None = None


def _agent() -> Any:
    from scholarlens.agent.graph import get_agent

    return get_agent()


def _store() -> IndexStore:
    from scholarlens.retrieve.retriever import get_retriever

    try:
        return get_retriever().store
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


@app.on_event("startup")
def _warm() -> None:
    def warm() -> None:
        try:
            from scholarlens.retrieve.encoders import get_reranker, get_text_encoder

            get_text_encoder()
            get_reranker()
            _agent()
            log.info("models warmed up")
        except Exception as e:  # index may not exist yet
            log.warning("warm-up skipped: %s", e)

    threading.Thread(target=warm, daemon=True).start()


@app.get("/health")
def health() -> dict[str, Any]:
    from scholarlens.llm import get_llm

    s = get_settings()
    store = IndexStore(s.p.index_dir / "main")
    return {
        "status": "ok",
        "index": store.manifest["counts"] if store.exists() else None,
        "llm_backend": s.llm.backend,
        "llm_model": s.llm.model,
        "llm_reachable": get_llm().health(),
    }


@app.post("/ask", response_model=None)
def ask(req: AskRequest) -> Any:
    filters = Filters(paper_ids=req.paper_ids, year_min=req.year_min, year_max=req.year_max)
    agent = _agent()
    if not req.stream:
        return agent.run(req.question, session_id=req.session_id, filters=filters)

    def events() -> Any:
        for ev in agent.stream(req.question, session_id=req.session_id, filters=filters):
            yield {"event": ev["type"], "data": json.dumps(ev, default=str)}

    return EventSourceResponse(events())


@app.get("/sources/{unit_id}", response_model=None)
def source(unit_id: str, format: str = Query("auto", pattern="^(auto|json|image)$")) -> Any:
    s = get_settings()
    u = _store().get(unit_id)
    if u is None:
        raise HTTPException(404, f"unknown source id {unit_id}")
    if format != "json" and u.image_path and (format == "image" or u.modality == "figure"):
        path = (s.p.parsed_dir / u.image_path).resolve()
        if not path.is_relative_to(s.p.parsed_dir.resolve()) or not path.exists():
            raise HTTPException(404, "image missing")
        return FileResponse(path, media_type="image/png")
    return JSONResponse(u.model_dump() | {"citation": u.citation()})


@app.get("/papers")
def papers() -> list[dict[str, Any]]:
    return sorted(_store().papers().values(), key=lambda p: p["paper_id"])


def _run_ingest_job(job_id: str, req: IngestRequest) -> None:
    from scholarlens.agent import graph as agent_graph
    from scholarlens.ingest.pipeline import run_ingest
    from scholarlens.retrieve import retriever as retriever_mod

    job = _jobs[job_id]
    if not _ingest_lock.acquire(blocking=False):
        job.update(status="rejected", error="another ingest is running")
        return
    try:
        job["status"] = "running"
        s = get_settings()
        ids = list(req.paper_ids or [])
        if req.arxiv_ids:
            import subprocess
            import sys

            subprocess.run(
                [sys.executable, "scripts/download_corpus.py", "--ids", ",".join(req.arxiv_ids)],
                cwd=s.root,
                check=False,
            )
            ids += req.arxiv_ids
        report = run_ingest(s, paper_ids=ids or None, use_llm=req.use_llm)
        # hot-reload the index for subsequent questions
        retriever_mod._retrievers.clear()
        agent_graph._agents.clear()
        job.update(status="done", report=report.to_dict(), finished=time.time())
    except Exception as e:
        log.exception("ingest job failed")
        job.update(status="failed", error=repr(e))
    finally:
        _ingest_lock.release()


@app.post("/ingest")
def ingest(req: IngestRequest, bg: BackgroundTasks) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "request": req.model_dump(),
        "created": time.time(),
    }
    bg.add_task(_run_ingest_job, job_id, req)
    return _jobs[job_id]


@app.get("/ingest/{job_id}")
def ingest_status(job_id: str) -> dict[str, Any]:
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[job_id]


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
