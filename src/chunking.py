"""Phase 3: Fixed-size, overlapping word-based text chunking."""

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import (
    CHUNKS_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EXTRACTED_DOCS_PATH,
)


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunking parameters to ensure deterministic, terminating splits.

    Args:
        chunk_size: Maximum number of words per chunk (must be > 0).
        chunk_overlap: Number of overlapping words between consecutive chunks
            (must be >= 0 and strictly less than chunk_size).

    Raises:
        ValueError: If parameters are invalid.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise ValueError("chunk_size must be an integer.")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise ValueError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than "
            f"chunk_size ({chunk_size})."
        )


def chunk_text_by_words(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split a text string into deterministic, fixed-size overlapping word chunks.

    Args:
        text: Input document text.
        chunk_size: Maximum number of words in each chunk.
        chunk_overlap: Number of overlapping words carried over to the next chunk.

    Returns:
        List of non-empty chunk text strings.
    """
    validate_chunk_params(chunk_size, chunk_overlap)

    if not text or not text.strip():
        return []

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split a single extracted document dictionary into chunk records with metadata.

    Preserves document boundaries so chunks never cross between documents.
    """
    validate_chunk_params(chunk_size, chunk_overlap)

    doc_id = str(document.get("doc_id", "")).strip()
    filename = str(document.get("filename", "")).strip()
    topic = str(document.get("topic", "")).strip()
    source_url = str(document.get("source_url", "")).strip()
    text = str(document.get("text", ""))

    if not doc_id or not filename:
        raise ValueError(
            f"Document record missing required identifiers: doc_id='{doc_id}', filename='{filename}'"
        )

    raw_chunks = chunk_text_by_words(
        text=text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunk_records: list[dict[str, Any]] = []
    for idx, chunk_text in enumerate(raw_chunks):
        word_count = len(chunk_text.split())
        if word_count == 0:
            continue

        record: dict[str, Any] = {
            "chunk_id": f"{doc_id}_chunk{idx:03d}",
            "document_id": doc_id,
            "source_filename": filename,
            "topic": topic,
            "chunk_index": idx,
            "chunk_text": chunk_text,
            "word_count": word_count,
        }
        if source_url:
            record["source_url"] = source_url

        chunk_records.append(record)

    return chunk_records


def load_extracted_documents(input_path: Path = EXTRACTED_DOCS_PATH) -> list[dict[str, Any]]:
    """Load extracted documents generated in Phase 2."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed documents file not found: {input_path}. Run Phase 2 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {input_path}")
    return data


def chunk_all_documents(
    input_path: Path = EXTRACTED_DOCS_PATH,
    output_path: Path = CHUNKS_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Load all processed documents, chunk them deterministically, and save JSON.

    Returns:
        Dictionary containing 'chunks' and 'summary'.
    """
    validate_chunk_params(chunk_size, chunk_overlap)
    documents = load_extracted_documents(input_path)

    all_chunks: list[dict[str, Any]] = []
    per_doc_counts: list[dict[str, Any]] = []

    for doc in documents:
        doc_chunks = chunk_document(
            document=doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(doc_chunks)
        per_doc_counts.append(
            {
                "document_id": doc.get("doc_id", ""),
                "source_filename": doc.get("filename", ""),
                "document_words": doc.get("word_count", 0),
                "chunk_count": len(doc_chunks),
            }
        )

    word_counts = [c["word_count"] for c in all_chunks]
    summary = {
        "total_documents": len(documents),
        "total_chunks": len(all_chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chunk_words": min(word_counts) if word_counts else 0,
        "max_chunk_words": max(word_counts) if word_counts else 0,
        "avg_chunk_words": round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0,
        "per_document_chunks": per_doc_counts,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {"chunks": all_chunks, "summary": summary}


def main() -> int:
    """CLI entrypoint for Phase 3 text chunking."""
    parser = argparse.ArgumentParser(description="Chunk extracted ML documents into overlapping passages.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Words per chunk (default: 500)")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Overlap words (default: 50)")
    args = parser.parse_args()

    result = chunk_all_documents(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    summary = result["summary"]

    print("=== Phase 3: Text Chunking Summary ===")
    print(f"Documents chunked : {summary['total_documents']}")
    print(f"Total chunks      : {summary['total_chunks']}")
    print(f"Chunk size        : {summary['chunk_size']} words")
    print(f"Chunk overlap     : {summary['chunk_overlap']} words")
    print(
        f"Chunk words (min/avg/max): "
        f"{summary['min_chunk_words']} / {summary['avg_chunk_words']} / {summary['max_chunk_words']}"
    )
    print(f"Saved chunks      : {CHUNKS_PATH}")
    return 0 if summary["total_chunks"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
