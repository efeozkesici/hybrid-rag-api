"""CLI: python -m app.ingest data/docs"""

import argparse
import asyncio
from pathlib import Path

from app import db
from app.chunking import chunk_text
from app.llm import OllamaClient
from app.retrieval import to_vector_literal

BATCH = 32


async def ingest_dir(directory: Path) -> None:
    await db.open_pool()
    llm = OllamaClient()
    try:
        files = sorted(p for p in directory.rglob("*") if p.suffix in {".md", ".txt"})
        for path in files:
            source = str(path.relative_to(directory))
            chunks = chunk_text(path.read_text(encoding="utf-8"))
            embeddings: list[list[float]] = []
            for i in range(0, len(chunks), BATCH):
                embeddings += await llm.embed(chunks[i : i + BATCH])

            async with db.pool.connection() as conn:
                for idx, (content, emb) in enumerate(zip(chunks, embeddings, strict=True)):
                    await conn.execute(
                        """
                        INSERT INTO chunks (source, chunk_index, content, embedding)
                        VALUES (%s, %s, %s, %s::vector)
                        ON CONFLICT (source, chunk_index)
                        DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
                        """,
                        (source, idx, content, to_vector_literal(emb)),
                    )
                # drop stale chunks if the file got shorter
                await conn.execute(
                    "DELETE FROM chunks WHERE source = %s AND chunk_index >= %s",
                    (source, len(chunks)),
                )
            print(f"ingested {source}: {len(chunks)} chunks")
    finally:
        await llm.aclose()
        await db.close_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed and store documents")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    asyncio.run(ingest_dir(args.directory))


if __name__ == "__main__":
    main()
