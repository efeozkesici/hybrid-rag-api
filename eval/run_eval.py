"""Compare retrieval modes on a golden set.

Usage:  python -m eval.run_eval [--k 3]

Metrics (document level, i.e. a hit is a chunk from the expected source file):
  hit@k  - fraction of questions with a correct chunk in the top k
  MRR    - mean reciprocal rank of the first correct chunk
"""

import argparse
import asyncio
import json
from pathlib import Path

from app import db
from app.llm import OllamaClient
from app.retrieval import retrieve

MODES = ["vector", "keyword", "hybrid", "hybrid+rerank"]


async def evaluate(golden_path: Path, k: int) -> None:
    rows = [json.loads(line) for line in golden_path.read_text().splitlines() if line.strip()]
    await db.open_pool()
    llm = OllamaClient()
    try:
        print(f"| mode | hit@{k} | MRR |")
        print("|---|---|---|")
        for mode in MODES:
            hits_at_k = 0
            rr_sum = 0.0
            for row in rows:
                hits, _ = await retrieve(llm, row["question"], mode, k)
                ranks = [i for i, h in enumerate(hits, 1) if h.source == row["source"]]
                if ranks:
                    hits_at_k += 1
                    rr_sum += 1.0 / ranks[0]
            n = len(rows)
            print(f"| {mode} | {hits_at_k / n:.2f} | {rr_sum / n:.2f} |")
    finally:
        await llm.aclose()
        await db.close_pool()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(evaluate(args.golden, args.k))
