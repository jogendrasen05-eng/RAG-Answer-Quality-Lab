"""Unit and integration tests for Phase 2 document processing."""

import csv
import json
from pathlib import Path

import pymupdf

from src.config import EXTRACTED_DOCS_PATH, METADATA_CSV_PATH
from src.document_loader import process_all_documents


def _write_metadata_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "doc_id",
        "filename",
        "format",
        "title",
        "topic",
        "source_name",
        "source_url",
        "license",
        "date_collected",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _create_sample_pdf(pdf_path: Path, text: str) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        doc.save(pdf_path)


def test_process_all_documents_handles_valid_and_broken_files(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdf"
    txt_dir = tmp_path / "txt"
    processed_dir = tmp_path / "processed"
    pdf_dir.mkdir()
    txt_dir.mkdir()
    processed_dir.mkdir()

    # Valid PDF
    _create_sample_pdf(
        pdf_dir / "valid.pdf",
        "Support Vector Machines maximize the margin between classes in feature space.",
    )
    # Blank/empty-text PDF
    _create_sample_pdf(pdf_dir / "blank.pdf", "")
    # Corrupted PDF bytes
    (pdf_dir / "corrupt.pdf").write_bytes(b"not-a-real-pdf-file")

    # Valid TXT with Phase 1 attribution header
    (txt_dir / "valid.txt").write_text(
        "Title: KNN\n"
        "Source: Test\n"
        "URL: https://example.com\n"
        "License: BSD\n"
        "------------------------------------------------------------\n"
        "K-Nearest Neighbors predicts labels from the closest training points in space.",
        encoding="utf-8",
    )
    # Empty TXT
    (txt_dir / "empty.txt").write_text("", encoding="utf-8")

    csv_path = tmp_path / "metadata.csv"
    _write_metadata_csv(
        csv_path,
        [
            {
                "doc_id": "d1",
                "filename": "valid.pdf",
                "format": "pdf",
                "title": "Valid PDF",
                "topic": "SVM",
                "source_name": "Test",
                "source_url": "https://example.com/1",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
            {
                "doc_id": "d2",
                "filename": "valid.txt",
                "format": "txt",
                "title": "Valid TXT",
                "topic": "KNN",
                "source_name": "Test",
                "source_url": "https://example.com/2",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
            {
                "doc_id": "d3",
                "filename": "missing.pdf",
                "format": "pdf",
                "title": "Missing PDF",
                "topic": "None",
                "source_name": "Test",
                "source_url": "https://example.com/3",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
            {
                "doc_id": "d4",
                "filename": "empty.txt",
                "format": "txt",
                "title": "Empty TXT",
                "topic": "None",
                "source_name": "Test",
                "source_url": "https://example.com/4",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
            {
                "doc_id": "d5",
                "filename": "corrupt.pdf",
                "format": "pdf",
                "title": "Corrupt PDF",
                "topic": "None",
                "source_name": "Test",
                "source_url": "https://example.com/5",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
            {
                "doc_id": "d6",
                "filename": "blank.pdf",
                "format": "pdf",
                "title": "Blank PDF",
                "topic": "None",
                "source_name": "Test",
                "source_url": "https://example.com/6",
                "license": "Test",
                "date_collected": "2026-12-19",
            },
        ],
    )

    out_json = processed_dir / "extracted_documents.json"
    summary_json = processed_dir / "extraction_summary.json"
    result = process_all_documents(
        metadata_path=csv_path,
        raw_pdf_dir=pdf_dir,
        raw_txt_dir=txt_dir,
        output_path=out_json,
        summary_path=summary_json,
    )

    assert result["summary"]["total_metadata_records"] == 6
    assert result["summary"]["processed_count"] == 2
    assert result["summary"]["pdf_count"] == 1
    assert result["summary"]["txt_count"] == 1
    assert result["summary"]["error_count"] == 4
    assert out_json.exists()
    assert summary_json.exists()

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert [d["doc_id"] for d in saved] == ["d1", "d2"]
    assert not saved[1]["text"].startswith("Title:")


def test_real_dataset_extraction_all_24_documents(tmp_path: Path) -> None:
    assert METADATA_CSV_PATH.exists()
    out_json = tmp_path / "extracted_documents.json"
    summary_json = tmp_path / "extraction_summary.json"

    result = process_all_documents(
        output_path=out_json,
        summary_path=summary_json,
    )
    summary = result["summary"]

    assert summary["total_metadata_records"] == 24
    assert summary["processed_count"] == 24
    assert summary["pdf_count"] == 12
    assert summary["txt_count"] == 12
    assert summary["error_count"] == 0
    assert all(d["char_count"] >= 50 and d["word_count"] >= 10 for d in result["documents"])
    assert EXTRACTED_DOCS_PATH.name == "extracted_documents.json"
