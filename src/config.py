"""Centralized project configuration and filesystem paths."""

from pathlib import Path

# Resolve repository root dynamically so scripts work regardless of working directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data directories and Phase 1/Phase 2 files
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_PDF_DIR: Path = RAW_DATA_DIR / "pdf"
RAW_TXT_DIR: Path = RAW_DATA_DIR / "txt"
PROCESSED_DIR: Path = DATA_DIR / "processed"

METADATA_CSV_PATH: Path = DATA_DIR / "metadata.csv"
EXTRACTED_DOCS_PATH: Path = PROCESSED_DIR / "extracted_documents.json"
EXTRACTION_SUMMARY_PATH: Path = PROCESSED_DIR / "extraction_summary.json"
CHUNKS_PATH: Path = PROCESSED_DIR / "chunks.json"

# Phase 4: Embeddings and FAISS vector store
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH: Path = PROCESSED_DIR / "faiss.index"
CHUNK_METADATA_PATH: Path = PROCESSED_DIR / "chunk_metadata.json"
INDEX_MANIFEST_PATH: Path = PROCESSED_DIR / "index_manifest.json"

# Phase 5: Retrieval defaults
DEFAULT_TOP_K: int = 3
DEFAULT_SIMILARITY_THRESHOLD: float | None = None

# Phase 6: LLM and RAG answer generation defaults
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_LLM_TEMPERATURE: float = 0.1
DEFAULT_LLM_TIMEOUT_SECONDS: float = 30.0
INSUFFICIENT_CONTEXT_MESSAGE: str = (
    "I could not find sufficient information in the provided documents to answer this question."
)

# Evaluation outputs directory (used in Phase 6 sample runs & Phase 7–8)
EVALUATION_DIR: Path = PROJECT_ROOT / "evaluation"
TEST_QUESTIONS_PATH: Path = EVALUATION_DIR / "test_questions.json"
DATASET_EVAL_REPORT_PATH: Path = EVALUATION_DIR / "dataset_report.md"
EVALUATION_RESULTS_DIR: Path = EVALUATION_DIR / "results"
RAG_SAMPLE_RESULTS_PATH: Path = EVALUATION_RESULTS_DIR / "rag_sample_results.json"
RAG_PIPELINE_REPORT_PATH: Path = EVALUATION_DIR / "rag_pipeline_report.md"
EVALUATION_REPORT_PATH: Path = EVALUATION_DIR / "evaluation_report.md"
DEFAULT_EVAL_TOP_K: int = 5

# Validation threshold for extracted text length
MIN_DOCUMENT_CHARS: int = 50

# Phase 3: Text chunking defaults (word-based)
DEFAULT_CHUNK_SIZE: int = 500
DEFAULT_CHUNK_OVERLAP: int = 50
