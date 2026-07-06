"""FastAPI app. Run:  uvicorn citesight.api.main:app --reload"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from citesight.agents.graph import build_graph
from citesight.config import get_settings
from citesight.indexing.stores import InMemoryBM25Index
from citesight.ingestion.pipeline import ingest_ticker
from citesight.retrieval.hybrid import build_hybrid_retriever

_state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    index_path = settings.data_dir / "pages.jsonl"
    index = InMemoryBM25Index.load(index_path) if index_path.exists() else InMemoryBM25Index()
    retriever = build_hybrid_retriever(index, settings)
    _state.update(settings=settings, index=index, retriever=retriever, graph=build_graph(retriever))
    yield
    _state.clear()


app = FastAPI(title="CiteSight", version="0.1.0", lifespan=lifespan)


class IngestRequest(BaseModel):
    ticker: str
    form: str = "10-K"
    limit: int = 1


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed_pages": len(_state["index"]),
        "llm": _state["settings"].has_llm,
    }


@app.post("/ingest")
async def ingest(req: IngestRequest) -> dict:
    settings = _state["settings"]
    index: InMemoryBM25Index = _state["index"]
    n = await run_in_threadpool(ingest_ticker, req.ticker, req.form, req.limit, index)
    index.save(settings.data_dir / "pages.jsonl")
    return {"ingested_pages": n, "total_pages": len(index)}


@app.post("/query")
async def query(req: QueryRequest) -> dict:
    result = await run_in_threadpool(_state["graph"].invoke, {"question": req.question})
    return {
        "question": req.question,
        "answer": result.get("answer"),
        "citations": result.get("citations", []),
        "verified": result.get("verified"),
        "groundedness": result.get("groundedness"),
        "verify_reason": result.get("verify_reason"),
        "attempts": result.get("attempts"),
    }
