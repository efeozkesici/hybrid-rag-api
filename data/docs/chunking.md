# Chunking documents for retrieval

Chunk size is a trade-off. Small chunks of 200 to 400 characters give precise matches but lose context. Large chunks of 1500 characters or more keep context but dilute the embedding and waste prompt tokens. A practical starting point is 600 to 900 characters.

Split on natural boundaries first: headings, then paragraphs, then sentences. Only fall back to a fixed window when a single paragraph is too long, and add an overlap of roughly 10 to 15 percent so a sentence cut at the boundary still appears whole in one chunk.

Store the source file and chunk index with every chunk so answers can cite where they came from, and re-ingestion can replace changed documents without duplicating them. Measure the effect of any chunking change with a small golden set of questions and a hit-rate metric instead of judging by eye.
