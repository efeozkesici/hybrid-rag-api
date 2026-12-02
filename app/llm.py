import asyncio
import logging

import httpx

from app.config import settings

log = logging.getLogger(__name__)


class OllamaClient:
    """Thin async client for Ollama with exponential-backoff retries."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=settings.ollama_url, timeout=settings.llm_timeout_s
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, path: str, payload: dict) -> dict:
        delay = 1.0
        for attempt in range(1, settings.max_retries + 1):
            try:
                response = await self._client.post(path, json=payload)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500 or attempt == settings.max_retries:
                    raise
                log.warning("ollama %s -> %s (attempt %d)", path, exc.response.status_code, attempt)
            except httpx.TransportError as exc:
                if attempt == settings.max_retries:
                    raise
                log.warning("ollama %s transport error: %r (attempt %d)", path, exc, attempt)
            await asyncio.sleep(delay)
            delay *= 2
        raise RuntimeError("unreachable")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        data = await self._post("/api/embed", {"model": settings.embed_model, "input": texts})
        return data["embeddings"]

    async def chat_json(self, messages: list[dict], schema: dict) -> str:
        """Chat call constrained to a JSON schema (Ollama structured outputs)."""
        data = await self._post(
            "/api/chat",
            {
                "model": settings.llm_model,
                "messages": messages,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0},
            },
        )
        return data["message"]["content"]
