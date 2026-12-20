"""Unit and integration tests for Phase 3 text chunking."""

import json
from pathlib import Path

import pytest

from src.chunking import (
    chunk_all_documents,
    chunk_document,
    chunk_text_by_words,
    validate_chunk_params,
)
from src.config import EXTRACTED_DOCS_PATH


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_validate_chunk_params_rejects_invalid_values(
    chunk_size: int, chunk_overlap: int
) -> None:
    with pytest.raises(ValueError):
        validate_chunk_params(chunk_size, chunk_overlap)


def test_chunk_text_handles_empty_and_short_text() -> None:
    assert chunk_text_by_words("", chunk_size=500, chunk_overlap=50) == []
    assert chunk_text_by_words("   \n\t ", chunk_size=500, chunk_overlap=50) == []

    short_text = " ".join(f"w{i}" for i in range(120))
    chunks = chunk_text_by_words(short_text, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 120


def test_chunk_text_exact_boundary_does_not_create_duplicate_tail() -> None:
    exact_500 = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text_by_words(exact_500, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 500


def test_chunk_text_overlap_and_determinism() -> None:
    text = " ".join(f"word{i}" for i in range(1050))
    chunks_a = chunk_text_by_words(text, chunk_size=500, chunk_overlap=50)
    chunks_b = chunk_text_by_words(text, chunk_size=500, chunk_overlap=50)

    assert chunks_a == chunks_b
    assert len(chunks_a) == 3

    words_0 = chunks_a[0].split()
    words_1 = chunks_a[1].split()
    words_2 = chunks_a[2].split()

    assert len(words_0) == 500
    assert len(words_1) == 500
    assert len(words_2) == 150  # 1050 - 900 = 150 remaining words
    assert words_0[-50:] == words_1[:50]
    assert words_1[-50:] == words_2[:50]


def test_chunk_document_preserves_metadata_and_boundaries() -> None:
    doc = {
        "doc_id": "doc_01",
        "filename": "sample.pdf",
        "topic": "Linear Regression",
        "source_url": "https://example.com/notes1.pdf",
        "text": " ".join(f"tok{i}" for i in range(600)),
    }
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 2

    first, second = chunks
    assert first["chunk_id"] == "doc_01_chunk000"
    assert second["chunk_id"] == "doc_01_chunk001"
    assert first["document_id"] == "doc_01"
    assert first["source_filename"] == "sample.pdf"
    assert first["topic"] == "Linear Regression"
    assert first["source_url"] == "https://example.com/notes1.pdf"
    assert first["chunk_index"] == 0
    assert second["chunk_index"] == 1
    assert first["word_count"] == 500
    assert second["word_count"] == 150


def test_chunk_all_documents_on_real_extracted_dataset(tmp_path: Path) -> None:
    if not EXTRACTED_DOCS_PATH.exists():
        pytest.skip("extracted_documents.json not yet generated")

    out_chunks = tmp_path / "chunks.json"
    result = chunk_all_documents(
        input_path=EXTRACTED_DOCS_PATH,
        output_path=out_chunks,
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = result["chunks"]
    summary = result["summary"]

    assert summary["total_documents"] == 24
    assert summary["total_chunks"] > 24
    assert out_chunks.exists()

    loaded = json.loads(out_chunks.read_text(encoding="utf-8"))
    assert len(loaded) == len(chunks)
    assert len({c["chunk_id"] for c in loaded}) == len(loaded)
    assert len({c["document_id"] for c in loaded}) == 24
    assert all(c["word_count"] > 0 and c["chunk_text"].strip() for c in loaded)
