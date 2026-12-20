"""Phase 5: Semantic retrieval over the persisted FAISS vector store."""

from pathlib import Path
import time
from typing import Any

import faiss

from src.config import (
    CHUNK_METADATA_PATH,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
)
from src.embeddings import embed_query, load_embedding_model
from src.vector_store import load_vector_store


class SemanticRetriever:
    """Retrieves Top-K semantically similar document chunks from FAISS.

    Note:
        Returned ``similarity_score`` values are cosine similarities (inner
        product of L2-normalized embeddings), typically in ``[-1.0, 1.0]``.
        Similarity scores measure geometric closeness in embedding space and
        are **not** calibrated confidence probabilities.
    """

    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = CHUNK_METADATA_PATH,
        manifest_path: Path = INDEX_MANIFEST_PATH,
        model_name: str | None = None,
        model: Any | None = None,
        index: faiss.Index | None = None,
        chunk_metadata: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the retriever, loading and reusing the index and model."""
        if index is not None and chunk_metadata is not None:
            self.index = index
            self.chunk_metadata = chunk_metadata
            self.manifest = manifest or {}
        else:
            self.index, self.chunk_metadata, self.manifest = load_vector_store(
                index_path=index_path,
                metadata_path=metadata_path,
                manifest_path=manifest_path,
            )

        if self.index.ntotal != len(self.chunk_metadata):
            raise ValueError(
                f"Index count ({self.index.ntotal}) does not match "
                f"metadata count ({len(self.chunk_metadata)})."
            )

        self.model_name = (
            model_name
            or self.manifest.get("embedding_model")
            or EMBEDDING_MODEL_NAME
        )
        # Load/reuse cached model once at initialization
        self.model = model if model is not None else load_embedding_model(self.model_name)

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> dict[str, Any]:
        """Search the FAISS index for the Top-K most relevant chunks.

        Args:
            query: Natural-language question.
            top_k: Number of top chunks to retrieve (must be > 0).
            similarity_threshold: Optional minimum cosine similarity score
                (disabled by default when ``None``). Results below this
                threshold are excluded.

        Returns:
            Dictionary containing query metadata, latency, and ranked results.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
        if similarity_threshold is not None and (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
        ):
            raise ValueError(
                f"similarity_threshold must be a number or None, got {similarity_threshold!r}."
            )

        clean_query = query.strip()
        start_time = time.perf_counter()

        if self.index.ntotal == 0:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return {
                "query": clean_query,
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
                "total_indexed_chunks": 0,
                "num_results": 0,
                "no_relevant_results": True,
                "latency_ms": round(elapsed_ms, 3),
                "embedding_model": self.model_name,
                "results": [],
            }

        query_vector = embed_query(
            query=clean_query,
            model_name=self.model_name,
            normalize=True,
            model=self.model,
        )

        search_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, search_k)

        raw_pairs: list[tuple[float, int]] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self.chunk_metadata):
                continue
            raw_pairs.append((float(score), int(idx)))

        # Sort explicitly in descending order of similarity score
        raw_pairs.sort(key=lambda pair: pair[0], reverse=True)

        results: list[dict[str, Any]] = []
        for score, idx in raw_pairs:
            if similarity_threshold is not None and score < float(similarity_threshold):
                continue

            meta = self.chunk_metadata[idx]
            item: dict[str, Any] = {
                "rank": len(results) + 1,
                "chunk_id": meta["chunk_id"],
                "document_id": meta["document_id"],
                "source_filename": meta["source_filename"],
                "topic": meta["topic"],
                "similarity_score": round(score, 4),
                "chunk_text": meta["chunk_text"],
            }
            if meta.get("source_url"):
                item["source_url"] = meta["source_url"]
            results.append(item)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return {
            "query": clean_query,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "total_indexed_chunks": int(self.index.ntotal),
            "num_results": len(results),
            "no_relevant_results": len(results) == 0,
            "latency_ms": round(elapsed_ms, 3),
            "embedding_model": self.model_name,
            "results": results,
        }


def search_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    retriever: SemanticRetriever | None = None,
) -> dict[str, Any]:
    """Convenience helper to run a single semantic search query."""
    active_retriever = retriever if retriever is not None else SemanticRetriever()
    return active_retriever.retrieve(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
