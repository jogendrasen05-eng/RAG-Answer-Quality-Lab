"""Phase 2: Document loading and text extraction for PDF and TXT files."""

import csv
import json
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

from src.config import (
    EXTRACTED_DOCS_PATH,
    EXTRACTION_SUMMARY_PATH,
    METADATA_CSV_PATH,
    MIN_DOCUMENT_CHARS,
    PROCESSED_DIR,
    RAW_PDF_DIR,
    RAW_TXT_DIR,
)
from src.text_cleaner import clean_text


def load_metadata(metadata_path: Path = METADATA_CSV_PATH) -> list[dict[str, str]]:
    """Load document metadata records from metadata.csv.

    Args:
        metadata_path: Path to the CSV file containing dataset metadata.

    Returns:
        List of metadata dictionaries, one per document row.

    Raises:
        FileNotFoundError: If metadata.csv does not exist.
    """
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        records: list[dict[str, str]] = []
        for row in reader:
            cleaned_row = {
                (k.strip() if k else ""): (v.strip() if v else "")
                for k, v in row.items()
                if k is not None
            }
            records.append(cleaned_row)
    return records


def extract_pdf_text(pdf_path: Path) -> tuple[str, int, int]:
    """Extract text page-by-page from a PDF using PyMuPDF.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Tuple of (combined_text, total_pages, pages_with_text).

    Raises:
        ValueError: If the PDF has zero pages or cannot be parsed.
    """
    page_texts: list[str] = []
    pages_with_text = 0

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError(f"PDF has 0 pages: {pdf_path.name}")

        for page in doc:
            page_text = page.get_text("text") or ""
            stripped = page_text.strip()
            if stripped:
                page_texts.append(stripped)
                pages_with_text += 1

    return "\n\n".join(page_texts), total_pages, pages_with_text


def extract_txt_text(txt_path: Path) -> str:
    """Read text from a TXT file with UTF-8 and Windows encoding fallback.

    Args:
        txt_path: Path to the TXT file.

    Returns:
        Raw string contents of the file.
    """
    try:
        return txt_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return txt_path.read_text(encoding="cp1252")
        except UnicodeDecodeError:
            return txt_path.read_text(encoding="utf-8", errors="replace")


def process_single_document(
    record: dict[str, str],
    raw_pdf_dir: Path = RAW_PDF_DIR,
    raw_txt_dir: Path = RAW_TXT_DIR,
    min_chars: int = MIN_DOCUMENT_CHARS,
) -> dict[str, Any]:
    """Extract, clean, and package a single document along with its metadata.

    Args:
        record: Metadata dictionary for one document from metadata.csv.
        raw_pdf_dir: Directory containing raw PDF files.
        raw_txt_dir: Directory containing raw TXT files.
        min_chars: Minimum cleaned character count required for valid extraction.

    Returns:
        Dictionary containing metadata, extraction statistics, and cleaned text.
    """
    doc_id = record.get("doc_id", "")
    filename = record.get("filename", "")
    doc_format = record.get("format", "").lower()

    if not filename or doc_format not in {"pdf", "txt"}:
        raise ValueError(
            f"Invalid metadata record for doc_id='{doc_id}': "
            f"filename='{filename}', format='{doc_format}'"
        )

    source_dir = raw_pdf_dir if doc_format == "pdf" else raw_txt_dir
    file_path = source_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Source file not found: {file_path}")

    if file_path.stat().st_size == 0:
        raise ValueError(f"Source file is empty (0 bytes): {filename}")

    if doc_format == "pdf":
        raw_text, total_pages, pages_with_text = extract_pdf_text(file_path)
        cleaned_text = clean_text(raw_text, strip_header=False)
    else:
        raw_text = extract_txt_text(file_path)
        cleaned_text = clean_text(raw_text, strip_header=True)
        total_pages = None
        pages_with_text = None

    if not cleaned_text or len(cleaned_text) < min_chars:
        raise ValueError(
            f"Extracted text is empty or too short ({len(cleaned_text)} chars): {filename}"
        )

    return {
        "doc_id": doc_id,
        "filename": filename,
        "format": doc_format,
        "title": record.get("title", ""),
        "topic": record.get("topic", ""),
        "source_name": record.get("source_name", ""),
        "source_url": record.get("source_url", ""),
        "license": record.get("license", ""),
        "date_collected": record.get("date_collected", ""),
        "char_count": len(cleaned_text),
        "word_count": len(cleaned_text.split()),
        "total_pages": total_pages,
        "pages_with_text": pages_with_text,
        "text": cleaned_text,
    }


def process_all_documents(
    metadata_path: Path = METADATA_CSV_PATH,
    raw_pdf_dir: Path = RAW_PDF_DIR,
    raw_txt_dir: Path = RAW_TXT_DIR,
    output_path: Path = EXTRACTED_DOCS_PATH,
    summary_path: Path = EXTRACTION_SUMMARY_PATH,
    min_chars: int = MIN_DOCUMENT_CHARS,
) -> dict[str, Any]:
    """Process all documents listed in metadata.csv and persist outputs to disk.

    Handles missing, empty, corrupted, or unreadable files gracefully by logging
    structured error entries instead of aborting the batch.

    Returns:
        Dictionary containing 'documents', 'errors', and 'summary'.
    """
    records = load_metadata(metadata_path)
    documents: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for record in records:
        try:
            doc = process_single_document(
                record=record,
                raw_pdf_dir=raw_pdf_dir,
                raw_txt_dir=raw_txt_dir,
                min_chars=min_chars,
            )
            documents.append(doc)
        except Exception as exc:
            errors.append(
                {
                    "doc_id": record.get("doc_id", ""),
                    "filename": record.get("filename", ""),
                    "format": record.get("format", ""),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    pdf_docs = [d for d in documents if d["format"] == "pdf"]
    txt_docs = [d for d in documents if d["format"] == "txt"]

    summary: dict[str, Any] = {
        "total_metadata_records": len(records),
        "processed_count": len(documents),
        "pdf_count": len(pdf_docs),
        "txt_count": len(txt_docs),
        "error_count": len(errors),
        "total_characters": sum(d["char_count"] for d in documents),
        "total_words": sum(d["word_count"] for d in documents),
        "total_pdf_pages": sum(d["total_pages"] or 0 for d in pdf_docs),
        "total_pdf_pages_with_text": sum(d["pages_with_text"] or 0 for d in pdf_docs),
        "per_document_stats": [
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "format": d["format"],
                "char_count": d["char_count"],
                "word_count": d["word_count"],
                "total_pages": d["total_pages"],
                "pages_with_text": d["pages_with_text"],
            }
            for d in documents
        ],
        "errors": errors,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(documents, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {"documents": documents, "errors": errors, "summary": summary}


def main() -> int:
    """Run Phase 2 document extraction from the command line and print statistics."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result = process_all_documents()
    summary = result["summary"]

    print("=== Phase 2: Document Processing Summary ===")
    print(f"Metadata records : {summary['total_metadata_records']}")
    print(f"Processed docs   : {summary['processed_count']}")
    print(f"  - PDFs         : {summary['pdf_count']}")
    print(f"  - TXTs         : {summary['txt_count']}")
    print(f"Errors           : {summary['error_count']}")
    print(f"Total words      : {summary['total_words']:,}")
    print(f"Total characters : {summary['total_characters']:,}")
    print(
        f"PDF pages (text) : {summary['total_pdf_pages_with_text']} / "
        f"{summary['total_pdf_pages']}"
    )
    print(f"Saved documents  : {EXTRACTED_DOCS_PATH}")
    print(f"Saved summary    : {EXTRACTION_SUMMARY_PATH}")

    if result["errors"]:
        print("\nErrors encountered:")
        for err in result["errors"]:
            print(f"  - [{err['doc_id']}] {err['filename']}: {err['error']}")

    return 0 if summary["processed_count"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
