# hybrid-rag-api

A small, production-style **RAG service**: hybrid retrieval (pgvector + PostgreSQL full-text search), Reciprocal Rank Fusion, an optional cross-encoder reranker, and **schema-validated, citation-grounded answers** from a local LLM. Built with FastAPI, asyncio, PostgreSQL and Ollama.

The goal of this repo is to show the parts of a RAG system that usually decide whether it works in production: retrieval quality you can measure, structured outputs you can trust, and failure handling.

## Architecture

```
            question
               |
        +------v------+
        |  /ask (API) |   FastAPI, async
        +------+------+
               |
   +-----------+-----------+
   |                       |
vector search          keyword search
(pgvector, HNSW)    (tsvector + GIN)
   |                       |
   +-----------+-----------+
               |
   Reciprocal Rank Fusion (k=60)
               |
   cross-encoder reranker (optional)
               |
        top-k chunks
               |
   LLM (Ollama) with JSON-schema constrained output
               |
   Pydantic validation + grounding check
   (retry once with error feedback)
               |
   { answerable, answer, confidence, citations[] }
```

## Features

- **Hybrid search**: dense (pgvector cosine, HNSW index) + lexical (Postgres `tsvector`, GIN index), merged with RRF. Both retrievers live in one PostgreSQL database.
- **Reranking**: optional cross-encoder (`BAAI/bge-reranker-base`) over the fused shortlist; the service falls back to plain hybrid search if it is not installed.
- **Structured outputs**: the answer schema is a Pydantic model, passed to Ollama as a JSON schema (constrained decoding) and validated again on the server.
- **Grounding checks**: an answerable response must include citations, and every cited chunk ID must be one of the retrieved chunks. Invalid output triggers one retry with the validation error fed back to the model.
- **Resilience**: async HTTP client with exponential-backoff retries on transport errors and 5xx (never on 4xx); clean 502/503 responses.
- **Observability basics**: per-stage latency (`embed`, `vector`, `keyword`, `rerank`, `generate`) returned with every response.
- **Evaluation**: `eval/run_eval.py` compares vector-only, keyword-only, hybrid and hybrid+rerank on a golden set (hit@k, MRR).
- **Tests and CI**: unit tests for fusion, chunking and the generation/validation loop (with a fake LLM); GitHub Actions runs `ruff` and `pytest`.

## Quickstart

Requirements: Docker, Python 3.12.

```bash
# 1. Start PostgreSQL (pgvector) and Ollama
docker compose up -d db ollama

# 2. Pull the models
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.1:8b

# 3. Install dependencies (add requirements-rerank.txt for the cross-encoder)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-rerank.txt   # optional, large download

# 4. Ingest the sample documents
cp .env.example .env
python -m app.ingest data/docs

# 5. Run the API
uvicorn app.main:app --reload
```

Ask a question:

```bash
curl -s localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "What does a PSI above 0.25 mean?"}' | python -m json.tool
```

Example response shape:

```json
{
  "answerable": true,
  "answer": "...",
  "confidence": "high",
  "citations": [{"chunk_id": 1, "quote": "..."}],
  "sources": [{"id": 1, "source": "drift-monitoring.md", "chunk_index": 0, "score": 0.0, "content": "..."}],
  "timings_ms": {"embed_ms": 0.0, "vector_ms": 0.0, "keyword_ms": 0.0, "rerank_ms": 0.0, "generate_ms": 0.0}
}
```

Inspect retrieval on its own with `GET /search?q=...&mode=vector|keyword|hybrid|hybrid%2Brerank`.

Using your own documents: put `.md` or `.txt` files in a folder and run `python -m app.ingest <folder>`. Re-ingesting replaces changed files without creating duplicates.

## Evaluation

```bash
python -m eval.run_eval --k 3
```

This prints a markdown table of hit@k and MRR per retrieval mode over `eval/golden.jsonl`. The sample golden set is deliberately small (8 questions); replace it with questions from your own corpus before drawing conclusions.

## Design decisions

- **`simple` text-search config**: language-agnostic, so it works for mixed Turkish/English text without language-specific stemming. Swap in a language config if your corpus is monolingual.
- **OR-joined tsquery**: a question rarely contains only words that appear in the target passage, so terms are OR-ed and ranked with `ts_rank_cd` rather than AND-ed.
- **RRF over score blending**: vector distances and full-text ranks are on different scales; rank-based fusion avoids calibrating them.
- **Reranker on the shortlist only**: cross-encoders are accurate but slow, so they run on the top 20 fused candidates, not the corpus.
- **Validate even with constrained decoding**: schema-constrained output guarantees the shape, not the content, so citations are checked against the retrieved set.

## Project layout

```
app/
  main.py        FastAPI app (/ask, /search, /health)
  retrieval.py   vector + keyword search, fusion, rerank orchestration
  fusion.py      Reciprocal Rank Fusion
  reranker.py    optional cross-encoder
  answer.py      prompt, schema validation, grounding check, retry
  llm.py         async Ollama client with backoff
  chunking.py    paragraph-aware chunking with overlap
  ingest.py      CLI: chunk, embed, upsert
  db.py          connection pool and schema (pgvector, tsvector)
eval/            golden set and retrieval evaluation
tests/           unit tests
data/docs/       sample documents
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

## Possible next steps

- Tracing and prompt versioning with Langfuse
- LLM-as-a-judge evaluation of answer faithfulness
- Streaming responses
- Query rewriting for follow-up questions

## License

MIT
