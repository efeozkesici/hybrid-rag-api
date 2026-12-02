import asyncio
import logging

from app.config import settings
from app.schemas import Hit

log = logging.getLogger(__name__)
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder  # optional dependency

        _model = CrossEncoder(settings.reranker_model)
    return _model


async def rerank(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    """Re-score candidates with a cross-encoder. Falls back to the input order if unavailable."""
    if not hits:
        return []
    try:
        model = await asyncio.to_thread(_get_model)
    except ImportError:
        log.warning("sentence-transformers not installed; skipping rerank")
        return hits[:top_k]

    scores = await asyncio.to_thread(model.predict, [(query, h.content) for h in hits])
    ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -float(pair[1]))
    out: list[Hit] = []
    for hit, score in ranked[:top_k]:
        hit.score = float(score)
        out.append(hit)
    return out
