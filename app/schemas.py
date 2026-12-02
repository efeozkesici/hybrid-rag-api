from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, model_validator


@dataclass
class Hit:
    id: int
    source: str
    chunk_index: int
    content: str
    score: float = 0.0


class Citation(BaseModel):
    chunk_id: int = Field(description="ID of a context chunk that supports the answer")
    quote: str = Field(description="Short supporting excerpt copied from that chunk")


class LLMAnswer(BaseModel):
    """Schema the LLM must follow (passed to Ollama as a JSON schema)."""

    answerable: bool = Field(description="False if the context does not contain the answer")
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation]

    @model_validator(mode="after")
    def _grounded(self) -> "LLMAnswer":
        if self.answerable and not self.citations:
            raise ValueError("an answerable response must include at least one citation")
        return self


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class SourceChunk(BaseModel):
    id: int
    source: str
    chunk_index: int
    score: float
    content: str


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation]
    sources: list[SourceChunk]
    timings_ms: dict[str, float]


class SearchResponse(BaseModel):
    mode: str
    hits: list[SourceChunk]
    timings_ms: dict[str, float]
