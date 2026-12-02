import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Query, Request

from app import db
from app.answer import OutputValidationError, generate_answer
from app.config import settings
from app.llm import OllamaClient
from app.retrieval import Mode, retrieve
from app.schemas import AskRequest, AskResponse, SearchResponse, SourceChunk

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.open_pool()
    app.state.llm = OllamaClient()
    yield
    await app.state.llm.aclose()
    await db.close_pool()


app = FastAPI(title="hybrid-rag-api", lifespan=lifespan)


def _to_sources(hits) -> list[SourceChunk]:
    return [
        SourceChunk(
            id=h.id, source=h.source, chunk_index=h.chunk_index, score=h.score, content=h.content
        )
        for h in hits
    ]


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/search", response_model=SearchResponse)
async def search(
    request: Request,
    q: str = Query(min_length=2),
    mode: Mode = "hybrid+rerank",
    top_k: int = Query(5, ge=1, le=20),
) -> SearchResponse:
    """Debug endpoint: inspect what each retrieval mode returns."""
    try:
        hits, timings = await retrieve(request.app.state.llm, q, mode, top_k)
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"embedding backend unavailable: {exc!r}") from exc
    return SearchResponse(mode=mode, hits=_to_sources(hits), timings_ms=timings)


@app.post("/ask", response_model=AskResponse)
async def ask(request: Request, body: AskRequest) -> AskResponse:
    llm: OllamaClient = request.app.state.llm
    mode: Mode = "hybrid+rerank" if settings.reranker == "cross-encoder" else "hybrid"

    try:
        hits, timings = await retrieve(llm, body.question, mode, body.top_k)
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"embedding backend unavailable: {exc!r}") from exc

    if not hits:
        return AskResponse(
            answerable=False, answer="", confidence="low", citations=[], sources=[],
            timings_ms=timings,
        )

    t = time.perf_counter()
    try:
        result = await generate_answer(llm, body.question, hits)
    except OutputValidationError as exc:
        raise HTTPException(502, str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"LLM backend unavailable: {exc!r}") from exc
    timings["generate_ms"] = (time.perf_counter() - t) * 1000

    return AskResponse(
        answerable=result.answerable,
        answer=result.answer,
        confidence=result.confidence,
        citations=result.citations,
        sources=_to_sources(hits),
        timings_ms={k: round(v, 1) for k, v in timings.items()},
    )
