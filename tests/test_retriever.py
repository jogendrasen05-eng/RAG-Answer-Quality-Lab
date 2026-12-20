"""Unit and integration tests for Phase 5 semantic retrieval."""

from pathlib import Path
import sys

import numpy as np
import pytest

from src.config import CHUNK_METADATA_PATH, FAISS_INDEX_PATH, INDEX_MANIFEST_PATH
from src.embeddings import normalize_embeddings
from src.retriever import SemanticRetriever
from src.search import main as search_cli_main
from src.vector_store import build_faiss_index, vector_store_exists


class _SyntheticEncoder:
    """Maps specific test queries/texts to orthogonal unit directions."""

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            if "supervised" in lower:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "overfitting" in lower:
                rows.append([0.0, 1.0, 0.0, 0.0])
            elif "support vector" in lower or "svm" in lower:
                rows.append([0.0, 0.0, 1.0, 0.0])
            elif "unrelated" in lower:
                rows.append([0.0, 0.0, 0.0, 1.0])
            else:
                rows.append([0.5, 0.5, 0.0, 0.0])
        return np.asarray(rows, dtype=np.float32)


def _make_synthetic_retriever() -> SemanticRetriever:
    encoder = _SyntheticEncoder()
    metadata = [
        {
            "chunk_id": "doc_01_chunk000",
            "document_id": "doc_01",
            "source_filename": "supervised.txt",
            "topic": "Supervised Learning",
            "chunk_index": 0,
            "chunk_text": "Supervised learning trains models using labeled inputs and targets.",
            "word_count": 9,
            "source_url": "https://example.com/sup",
        },
        {
            "chunk_id": "doc_02_chunk000",
            "document_id": "doc_02",
            "source_filename": "overfitting.txt",
            "topic": "Overfitting and Underfitting",
            "chunk_index": 0,
            "chunk_text": "Overfitting happens when a model memorizes noise in training data.",
            "word_count": 10,
            "source_url": "https://example.com/overfit",
        },
        {
            "chunk_id": "doc_03_chunk000",
            "document_id": "doc_03",
            "source_filename": "svm.pdf",
            "topic": "Support Vector Machines",
            "chunk_index": 0,
            "chunk_text": "Support Vector Machines maximize the margin between classes.",
            "word_count": 8,
            "source_url": "https://example.com/svm",
        },
        {
            "chunk_id": "doc_04_chunk000",
            "document_id": "doc_04",
            "source_filename": "general.txt",
            "topic": "General ML",
            "chunk_index": 0,
            "chunk_text": "General machine learning concepts bridge regression and classification.",
            "word_count": 8,
            "source_url": "https://example.com/gen",
        },
    ]
    vecs = normalize_embeddings(encoder.encode([m["chunk_text"] for m in metadata]))
    index = build_faiss_index(vecs)
    return SemanticRetriever(
        model_name="synthetic-test-model",
        model=encoder,
        index=index,
        chunk_metadata=metadata,
        manifest={"embedding_model": "synthetic-test-model"},
    )


def test_valid_query_retrieval_ranking_and_metadata() -> None:
    retriever = _make_synthetic_retriever()
    res = retriever.retrieve("What is supervised learning?", top_k=3)

    assert res["num_results"] == 3
    assert res["no_relevant_results"] is False
    results = res["results"]
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["chunk_id"] == "doc_01_chunk000"
    assert results[0]["source_filename"] == "supervised.txt"
    assert results[0]["topic"] == "Supervised Learning"
    assert results[0]["source_url"] == "https://example.com/sup"
    assert results[0]["similarity_score"] >= results[1]["similarity_score"] >= results[2]["similarity_score"]


def test_top_k_behavior_and_repeated_query_consistency() -> None:
    retriever = _make_synthetic_retriever()
    res1 = retriever.retrieve("Explain overfitting", top_k=2)
    res2 = retriever.retrieve("Explain overfitting", top_k=2)

    assert len(res1["results"]) == 2
    assert res1["results"] == res2["results"]

    # Requesting top_k larger than corpus size should return all indexed chunks cleanly
    res_large = retriever.retrieve("Explain overfitting", top_k=10)
    assert len(res_large["results"]) == 4


def test_similarity_threshold_filtering_and_no_results() -> None:
    retriever = _make_synthetic_retriever()
    # "unrelated" maps to [0,0,0,1], orthogonal to all 4 indexed vectors (score = 0.0)
    unfiltered = retriever.retrieve("Completely unrelated topic", top_k=3)
    assert unfiltered["num_results"] == 3

    filtered = retriever.retrieve(
        "Completely unrelated topic", top_k=3, similarity_threshold=0.5
    )
    assert filtered["num_results"] == 0
    assert filtered["no_relevant_results"] is True
    assert filtered["results"] == []


def test_invalid_query_and_top_k_and_missing_index(tmp_path: Path) -> None:
    retriever = _make_synthetic_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve("", top_k=3)
    with pytest.raises(ValueError):
        retriever.retrieve("   \n  ", top_k=3)
    with pytest.raises(ValueError):
        retriever.retrieve("What is SVM?", top_k=0)
    with pytest.raises(ValueError):
        retriever.retrieve("What is SVM?", top_k=-2)

    with pytest.raises(FileNotFoundError):
        SemanticRetriever(
            index_path=tmp_path / "missing.index",
            metadata_path=tmp_path / "missing_meta.json",
            manifest_path=tmp_path / "missing_manifest.json",
            model=_SyntheticEncoder(),
        )


def test_search_cli_handles_bad_inputs_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["src.search", "--query", "   ", "--top-k", "3"])
    assert search_cli_main() == 1

    monkeypatch.setattr(sys, "argv", ["src.search", "--query", "SVM", "--top-k", "0"])
    assert search_cli_main() == 1


def test_real_dataset_retriever_end_to_end() -> None:
    if not vector_store_exists(FAISS_INDEX_PATH, CHUNK_METADATA_PATH, INDEX_MANIFEST_PATH):
        pytest.skip("Real FAISS vector store not yet built")

    retriever = SemanticRetriever()
    res = retriever.retrieve("What is overfitting and how does regularization help?", top_k=3)

    assert res["total_indexed_chunks"] == 242
    assert res["num_results"] == 3
    scores = [r["similarity_score"] for r in res["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(r["source_filename"] and r["chunk_id"] and r["chunk_text"] for r in res["results"])
