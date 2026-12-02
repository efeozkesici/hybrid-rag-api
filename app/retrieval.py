import re
import time
from typing import Literal

from app import db
from app.config import settings
from app.fusion import reciprocal_rank_fusion
from app.llm import OllamaClient
from app.reranker import rerank
from app.schemas import Hit

Mode = Literal["vector", "keyword", "hybrid", "hybrid+rerank"]


def to_vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def to_or_tsquery(query: str) -> str | None:
    """Turn free text into an OR-joined tsquery string ('foo | bar'). Only \\w tokens survive."""
    tokens = re.findall(r"\w+", query.lower())
    return " | ".join(tokens) if tokens else None


def _row_to_hit(row: dict) -> Hit:
    return Hit(
        id=row["id"],
        source=row["source"],
        chunk_index=row["chunk_index"],
        content=row["content"],
    )


async def vector_search(embedding: list[float], limit: int) -> list[Hit]:
    sql = """
        SELECT id, source, chunk_index, content
        FROM chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    async with db.pool.connection() as conn:
        cur = await conn.execute(sql, (to_vector_literal(embedding), limit))
        return [_row_to_hit(r) for r in await cur.fetchall()]


async def keyword_search(query: str, limit: int) -> list[Hit]:
    tsquery = to_or_tsquery(query)
    if tsquery is None:
        return []
    sql = """
        SELECT id, source, chunk_index, content
        FROM chunks, to_tsquery('simple', %s) AS q
        WHERE tsv @@ q
        ORDER BY ts_rank_cd(tsv, q) DESC
        LIMIT %s
    """
    async with db.pool.connection() as conn:
        cur = await conn.execute(sql, (tsquery, limit))
        return [_row_to_hit(r) for r in await cur.fetchall()]


async def retrieve(
    llm: OllamaClient, query: str, mode: Mode = "hybrid+rerank", top_k: int | None = None
) -> tuple[list[Hit], dict[str, float]]:
    top_k = top_k or settings.top_k_final
    n = settings.top_k_candidates
    timings: dict[str, float] = {}
    vec_hits: list[Hit] = []
    kw_hits: list[Hit] = []

    if mode != "keyword":
        t = time.perf_counter()
        embedding = (await llm.embed([query]))[0]
        timings["embed_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        vec_hits = await vector_search(embedding, n)
        timings["vector_ms"] = (time.perf_counter() - t) * 1000

    if mode != "vector":
        t = time.perf_counter()
        kw_hits = await keyword_search(query, n)
        timings["keyword_ms"] = (time.perf_counter() - t) * 1000

    if mode == "vector":
        ranked = vec_hits
    elif mode == "keyword":
        ranked = kw_hits
    else:
        by_id = {h.id: h for h in vec_hits + kw_hits}
        fused = reciprocal_rank_fusion(
            [[h.id for h in vec_hits], [h.id for h in kw_hits]], k=settings.rrf_k
        )
        ranked = []
        for doc_id, score in fused:
            hit = by_id[doc_id]
            hit.score = score
            ranked.append(hit)

    if mode == "hybrid+rerank":
        t = time.perf_counter()
        ranked = await rerank(query, ranked[:n], top_k)
        timings["rerank_ms"] = (time.perf_counter() - t) * 1000

    return ranked[:top_k], timings
