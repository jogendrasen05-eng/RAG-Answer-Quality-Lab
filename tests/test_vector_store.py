"""Unit and integration tests for Phase 4 embeddings and FAISS vector store."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import CHUNK_METADATA_PATH, FAISS_INDEX_PATH, INDEX_MANIFEST_PATH
from src.embeddings import embed_query, embed_texts, normalize_embeddings
from src.vector_store import (
    build_and_save_vector_store,
    build_faiss_index,
    load_vector_store,
    vector_store_exists,
)


class _DummyEmbeddingModel:
    """Deterministic lightweight encoder for isolated vector store tests."""

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            v = np.array(
                [
                    1.0 if "supervised" in lower else 0.1,
                    1.0 if "overfitting" in lower else 0.1,
                    1.0 if "clustering" in lower else 0.1,
                    float(len(lower) % 7 + 1) * 0.05,
                ],
                dtype=np.float32,
            )
            vectors.append(v)
        return np.vstack(vectors)


def test_normalize_embeddings_produces_unit_norms_and_handles_zero_row() -> None:
    arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = normalize_embeddings(arr)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], np.array([0.0, 0.0], dtype=np.float32))


def test_embed_texts_and_query_validation() -> None:
    model = _DummyEmbeddingModel()
    vecs = embed_texts(["Supervised learning guide"], model=model)
    qvec = embed_query("What is supervised learning?", model=model)
    assert vecs.shape == (1, 4)
    assert qvec.shape == (1, 4)
    assert np.isclose(np.linalg.norm(qvec[0]), 1.0, atol=1e-6)

    with pytest.raises(ValueError):
        embed_texts([], model=model)
    with pytest.raises(ValueError):
        embed_query("   ", model=model)


def test_build_save_load_and_reuse_existing_vector_store(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.json"
    chunks = [
        {
            "chunk_id": "doc_01_chunk000",
            "document_id": "doc_01",
            "source_filename": "sup.txt",
            "topic": "Supervised Learning",
            "chunk_index": 0,
            "chunk_text": "Supervised learning uses labeled examples.",
            "word_count": 5,
            "source_url": "https://example.com/1",
        },
        {
            "chunk_id": "doc_02_chunk000",
            "document_id": "doc_02",
            "source_filename": "clust.txt",
            "topic": "Clustering",
            "chunk_index": 0,
            "chunk_text": "Clustering groups unlabeled data points.",
            "word_count": 5,
            "source_url": "https://example.com/2",
        },
    ]
    chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    idx_path = tmp_path / "faiss.index"
    meta_path = tmp_path / "chunk_metadata.json"
    man_path = tmp_path / "index_manifest.json"
    model = _DummyEmbeddingModel()

    build_res = build_and_save_vector_store(
        chunks_path=chunks_path,
        model_name="dummy-model",
        index_path=idx_path,
        metadata_path=meta_path,
        manifest_path=man_path,
        force_rebuild=False,
        model=model,
    )
    assert build_res["rebuilt"] is True
    assert build_res["total_chunks"] == 2
    assert vector_store_exists(idx_path, meta_path, man_path)

    # Second call without force_rebuild should reuse persisted files
    reuse_res = build_and_save_vector_store(
        chunks_path=chunks_path,
        model_name="dummy-model",
        index_path=idx_path,
        metadata_path=meta_path,
        manifest_path=man_path,
        force_rebuild=False,
        model=model,
    )
    assert reuse_res["rebuilt"] is False
    assert reuse_res["total_chunks"] == 2

    index, meta, manifest = load_vector_store(idx_path, meta_path, man_path)
    assert index.ntotal == 2
    assert len(meta) == 2
    assert manifest["embedding_model"] == "dummy-model"
    assert manifest["normalized"] is True


def test_build_faiss_index_rejects_empty() -> None:
    with pytest.raises(ValueError):
        build_faiss_index(np.empty((0, 4), dtype=np.float32))


def test_real_persisted_vector_store_integrity() -> None:
    if not vector_store_exists(FAISS_INDEX_PATH, CHUNK_METADATA_PATH, INDEX_MANIFEST_PATH):
        pytest.skip("Real FAISS vector store not yet built")

    index, meta, manifest = load_vector_store(
        FAISS_INDEX_PATH, CHUNK_METADATA_PATH, INDEX_MANIFEST_PATH
    )
    assert index.ntotal == 242
    assert len(meta) == 242
    assert manifest["total_chunks"] == 242
    assert manifest["embedding_dimension"] == index.d
    assert manifest["normalized"] is True
