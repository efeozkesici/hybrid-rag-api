def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Paragraph-aware chunking.

    Paragraphs are packed together up to ``max_chars``. A single paragraph longer than
    ``max_chars`` is split with a sliding window that overlaps by ``overlap`` characters.
    """
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            step = max_chars - overlap
            for start in range(0, len(paragraph), step):
                piece = paragraph[start : start + max_chars]
                chunks.append(piece)
                if start + max_chars >= len(paragraph):
                    break
            continue

        if current and len(current) + 2 + len(paragraph) > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph

    if current:
        chunks.append(current)
    return chunks
