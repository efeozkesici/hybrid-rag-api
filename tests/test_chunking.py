import pytest

from app.chunking import chunk_text


def test_packs_short_paragraphs_together():
    text = "alpha\n\nbeta\n\ngamma"
    assert chunk_text(text, max_chars=100, overlap=10) == ["alpha\n\nbeta\n\ngamma"]


def test_splits_when_limit_exceeded():
    text = "a" * 60 + "\n\n" + "b" * 60
    chunks = chunk_text(text, max_chars=100, overlap=10)
    assert chunks == ["a" * 60, "b" * 60]


def test_long_paragraph_uses_overlapping_window():
    chunks = chunk_text("x" * 250, max_chars=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert sum(len(c) for c in chunks) > 250  # overlap means some characters repeat
    assert chunks[0][-20:] == chunks[1][:20]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=10, overlap=10)


def test_empty_text():
    assert chunk_text("  \n\n  ") == []
