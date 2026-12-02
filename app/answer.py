import json
import logging

from pydantic import ValidationError

from app.schemas import Hit, LLMAnswer

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You answer questions strictly from the provided context chunks. "
    "Each chunk starts with its ID in square brackets. "
    "Cite the chunk IDs you used, with a short quote copied from each chunk. "
    "If the context does not contain the answer, set answerable to false, "
    "answer to an empty string, and citations to an empty list. "
    "Respond with JSON that matches the given schema and nothing else."
)


class OutputValidationError(RuntimeError):
    """The LLM never produced a valid, grounded answer."""


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(f"[{h.id}] (source: {h.source})\n{h.content}" for h in hits)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


async def generate_answer(llm, question: str, hits: list[Hit], max_attempts: int = 2) -> LLMAnswer:
    """Ask the LLM for a schema-constrained answer, validate it, and retry with error feedback.

    Beyond schema validation, every cited chunk ID must belong to the retrieved set, so the
    model cannot cite chunks it never saw.
    """
    messages = build_messages(question, hits)
    schema = LLMAnswer.model_json_schema()
    valid_ids = {h.id for h in hits}
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        raw = await llm.chat_json(messages, schema)
        try:
            parsed = LLMAnswer.model_validate_json(raw)
            unknown = [c.chunk_id for c in parsed.citations if c.chunk_id not in valid_ids]
            if unknown:
                raise ValueError(f"citations reference unknown chunk IDs: {unknown}")
            return parsed
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            log.warning("invalid LLM output (attempt %d): %s", attempt, exc)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"Your previous output was invalid: {exc}. "
                    "Return corrected JSON only.",
                },
            ]

    raise OutputValidationError(f"no valid answer after {max_attempts} attempts: {last_error}")
