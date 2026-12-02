# Hybrid search: combining keyword and vector retrieval

Vector search captures meaning: a query about "car repair" can match a passage about "fixing an automobile". It is weak on exact tokens such as error codes, product IDs or rare names. Keyword search (full-text search, BM25-style ranking) is the opposite: precise on exact terms, blind to paraphrase. Running both and merging the results covers both failure modes.

Reciprocal Rank Fusion (RRF) is a simple way to merge rankings without calibrating scores. Each document gets the sum of 1 / (k + rank) over every ranking it appears in. A value of k = 60 is the common default and rarely needs tuning.

After fusion, a cross-encoder reranker can re-score the top 20 to 50 candidates. A cross-encoder reads the query and the passage together, so it is more accurate than embedding similarity but too slow to run over the whole corpus. Use it only on the shortlist.

In PostgreSQL, pgvector provides the vector index (HNSW or IVFFlat) and tsvector with a GIN index provides full-text search, so both retrievers can live in one database.
