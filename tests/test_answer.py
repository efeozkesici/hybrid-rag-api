import asyncio
import json

import pytest

from app.answer import OutputValidationError, generate_answer
from app.retrieval import to_or_tsquery
from app.schemas import Hit

HITS = [
    Hit(id=1, source="a.md", chunk_index=0, content="PSI above 0.25 is a major shift."),
    Hit(id=2, source="a.md", chunk_index=1, content="Alert on rates, not single events."),
]


class FakeLLM:
    """Returns queued raw responses and records the messages it was called with."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    async def chat_json(self, messages, schema):
        self.calls.append(messages)
        return self.responses.pop(0)


def good(chunk_id: int = 1) -> str:
    return json.dumps(
        {
            "answerable": True,
            "answer": "It signals a major shift.",
            "confidence": "high",
            "citations": [{"chunk_id": chunk_id, "quote": "PSI above 0.25"}],
        }
    )


def test_valid_answer_passes():
    llm = FakeLLM(good())
    result = asyncio.run(generate_answer(llm, "What does PSI > 0.25 mean?", HITS))
    assert result.answerable and result.citations[0].chunk_id == 1
    assert len(llm.calls) == 1


def test_retries_with_error_feedback_on_invalid_json():
    llm = FakeLLM("not json at all", good())
    result = asyncio.run(generate_answer(llm, "q?", HITS))
    assert result.answer
    assert len(llm.calls) == 2
    assert "invalid" in llm.calls[1][-1]["content"].lower()


def test_rejects_citation_of_unseen_chunk():
    llm = FakeLLM(good(chunk_id=99), good(chunk_id=99))
    with pytest.raises(OutputValidationError):
        asyncio.run(generate_answer(llm, "q?", HITS))


def test_answerable_without_citations_is_invalid():
    bad = json.dumps(
        {"answerable": True, "answer": "x", "confidence": "low", "citations": []}
    )
    llm = FakeLLM(bad, good())
    result = asyncio.run(generate_answer(llm, "q?", HITS))
    assert result.citations


def test_unanswerable_response_is_allowed():
    resp = json.dumps(
        {"answerable": False, "answer": "", "confidence": "low", "citations": []}
    )
    result = asyncio.run(generate_answer(FakeLLM(resp), "unrelated?", HITS))
    assert result.answerable is False


def test_tsquery_builder():
    assert to_or_tsquery("PSI > 0.25, what?") == "psi | 0 | 25 | what"
    assert to_or_tsquery("!!!") is None
