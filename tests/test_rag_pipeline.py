"""Unit and integration tests for Phase 6 grounded RAG pipeline."""

import sys

import numpy as np
import pytest

from src.config import (
    CHUNK_METADATA_PATH,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
    INSUFFICIENT_CONTEXT_MESSAGE,
)
from src.embeddings import normalize_embeddings
from src.llm_client import LLMGenerationError
from src.rag_pipeline import (
    RAGPipeline,
    construct_context_and_sources,
    validate_citations,
)
from src.retriever import SemanticRetriever
from src.vector_store import build_faiss_index, vector_store_exists


class _DummyEncoder:
    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            if "overfitting" in low:
                rows.append([1.0, 0.0, 0.0])
            elif "supervised" in low:
                rows.append([0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0])
        return np.asarray(rows, dtype=np.float32)


def _make_test_retriever() -> SemanticRetriever:
    encoder = _DummyEncoder()
    metadata = [
        {
            "chunk_id": "doc_16_chunk000",
            "document_id": "doc_16",
            "source_filename": "google_mlcc_overfitting.txt",
            "topic": "Overfitting and Underfitting",
            "chunk_index": 0,
            "chunk_text": "Overfitting occurs when a model memorizes training data and fails to generalize.",
            "word_count": 12,
            "source_url": "https://example.com/overfitting",
        },
        {
            "chunk_id": "doc_14_chunk000",
            "document_id": "doc_14",
            "source_filename": "google_intro_supervised_learning.txt",
            "topic": "Supervised Learning",
            "chunk_index": 0,
            "chunk_text": "Supervised learning trains a model using labeled examples.",
            "word_count": 8,
            "source_url": "https://example.com/supervised",
        },
    ]
    vecs = normalize_embeddings(encoder.encode([m["chunk_text"] for m in metadata]))
    index = build_faiss_index(vecs)
    return SemanticRetriever(
        model_name="dummy-encoder",
        model=encoder,
        index=index,
        chunk_metadata=metadata,
        manifest={"embedding_model": "dummy-encoder"},
    )


class _MockLLMClient:
    def __init__(self, response_text: str) -> None:
        self.model_name = "mock-gemini"
        self.response_text = response_text
        self.call_count = 0

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        self.call_count += 1
        return {
            "text": self.response_text,
            "model_name": self.model_name,
            "latency_seconds": 0.015,
        }


def test_construct_context_and_citation_validation() -> None:
    chunks = [
        {
            "chunk_id": "doc_14_chunk000",
            "document_id": "doc_14",
            "source_filename": "google_intro_supervised_learning.txt",
            "topic": "Supervised Learning",
            "similarity_score": 0.9123,
            "chunk_text": "Supervised learning uses labeled data.",
        }
    ]
    ctx, sources = construct_context_and_sources(chunks)
    assert "[S1]" in ctx
    assert "google_intro_supervised_learning.txt" in ctx
    assert len(sources) == 1
    assert sources[0]["citation_id"] == "S1"

    valid = validate_citations("Models learn from labeled data [S1].", sources)
    assert valid["is_valid"] is True
    assert valid["valid_citations"] == ["S1"]
    assert valid["invalid_citations"] == []

    invalid = validate_citations("Claim [S1] and fabricated [S9].", sources)
    assert invalid["is_valid"] is False
    assert invalid["invalid_citations"] == ["S9"]


def test_rag_pipeline_empty_question_raises() -> None:
    pipeline = RAGPipeline(
        retriever=_make_test_retriever(),
        llm_client=_MockLLMClient("unused"),
    )
    with pytest.raises(ValueError):
        pipeline.answer_question("   ")


def test_rag_pipeline_empty_retrieval_skips_llm_call() -> None:
    llm = _MockLLMClient("Should not be called")
    pipeline = RAGPipeline(retriever=_make_test_retriever(), llm_client=llm)

    res = pipeline.answer_question(
        "Unrelated topic", top_k=2, similarity_threshold=0.9
    )
    assert llm.call_count == 0
    assert res["answer"] == INSUFFICIENT_CONTEXT_MESSAGE
    assert res["sources"] == []
    assert res["retrieved_chunks"] == []
    assert res["generation_latency"] == 0.0


def test_rag_pipeline_successful_formatted_response_and_invalid_citation_detection() -> None:
    llm = _MockLLMClient(
        "Overfitting occurs when a model memorizes training data [S1]."
    )
    pipeline = RAGPipeline(retriever=_make_test_retriever(), llm_client=llm)
    res = pipeline.answer_question("Explain overfitting", top_k=2)

    assert res["question"] == "Explain overfitting"
    assert "[S1]" in res["answer"]
    assert res["model_name"] == "mock-gemini"
    assert len(res["sources"]) == 2
    assert len(res["retrieved_chunks"]) == 2
    assert res["sources"][0]["citation_id"] == "S1"
    assert res["sources"][0]["source_filename"] == "google_mlcc_overfitting.txt"
    assert res["citation_validation"]["is_valid"] is True
    assert res["retrieval_latency"] >= 0.0
    assert res["generation_latency"] >= 0.0
    assert res["total_latency"] >= 0.0

    bad_llm = _MockLLMClient("Overfitting is explained in [S99].")
    bad_pipeline = RAGPipeline(retriever=_make_test_retriever(), llm_client=bad_llm)
    bad_res = bad_pipeline.answer_question("Explain overfitting", top_k=1)
    assert bad_res["citation_validation"]["is_valid"] is False
    assert bad_res["citation_validation"]["invalid_citations"] == ["S99"]


def test_rag_pipeline_propagates_llm_failure() -> None:
    class _FailingLLM:
        model_name = "mock-gemini"

        def generate(self, system_prompt: str, user_prompt: str) -> dict:
            raise LLMGenerationError("Simulated API outage")

    pipeline = RAGPipeline(retriever=_make_test_retriever(), llm_client=_FailingLLM())
    with pytest.raises(LLMGenerationError, match="Simulated API outage"):
        pipeline.answer_question("Explain overfitting", top_k=1)


def test_rag_pipeline_integrates_with_real_retriever_when_index_exists() -> None:
    if not vector_store_exists(FAISS_INDEX_PATH, CHUNK_METADATA_PATH, INDEX_MANIFEST_PATH):
        pytest.skip("Real FAISS vector store not yet built")

    retriever = SemanticRetriever()
    mock_llm = _MockLLMClient("Grounded answer from real retrieved context [S1].")
    pipeline = RAGPipeline(retriever=retriever, llm_client=mock_llm)
    res = pipeline.answer_question("What is supervised learning?", top_k=3)

    assert len(res["retrieved_chunks"]) == 3
    assert len(res["sources"]) == 3
    assert res["citation_validation"]["is_valid"] is True
