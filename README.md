# RAG Answer Quality Lab

**UrSpayce AI Labs Project**

## Problem Statement

Retrieval-Augmented Generation (RAG) systems frequently fail in two distinct ways that standard QA demos hide:

1. **Retrieval failure** — the vector search fails to fetch the right source passages.
2. **Faithfulness hallucination** — the LLM ignores or extrapolates beyond the retrieved context.

**RAG Answer Quality Lab** solves this by decoupling semantic retrieval evaluation from claim-level answer faithfulness auditing over a verified Machine Learning educational corpus.

## Project Objectives

Build an understandable, reproducible Retrieval-Augmented Generation (RAG) question-answering system over a curated collection of 24 genuine Machine Learning educational documents, alongside an evaluation harness and interactive dashboard that measure:

1. **Retrieval Hit-Rate (`Hit@1`, `Hit@3`, `Hit@5`, `MRR`)** — whether the retriever surfaces the expected relevant source documents for test queries.
2. **Answer Faithfulness & Refusal Accuracy** — whether generated answers remain strictly grounded in the retrieved context without unsupported claims or invented sources.

## Architecture Diagram

```mermaid
flowchart LR
    A["24 ML Docs (12 PDF, 12 TXT)"] --> B["Document Loader & Cleaner (PyMuPDF)"]
    B --> C["Word Chunker (500 words, 50 overlap -> 242 chunks)"]
    C --> D["Sentence Transformer (all-MiniLM-L6-v2)"]
    D --> E["FAISS IndexFlatIP (384-dim L2-normalized)"]
    Q["User Question"] --> D
    E --> F["Semantic Retriever (Top-K & Threshold)"]
    F --> G["Context Builder [S1..Sk]"]
    G --> H["Gemini LLM (Grounded Prompt)"]
    H --> I["Grounded Answer + Citations"]
    F --> J["Phase 8 Eval Harness & Phase 9 Streamlit UI"]
    I --> J
```

## Technology Stack

- **Language & Testing:** Python `3.13.13` (`python 3.11+` compatible), `pytest`
- **Ingestion & Chunking:** `PyMuPDF`, custom deterministic word chunker (`src/chunking.py`)
- **Embeddings & Vector Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), `PyTorch`, `faiss-cpu`, `NumPy`
- **LLM & Config:** `google-genai` (`gemini-3.5-flash-lite`), `python-dotenv`, Streamlit Secrets (`st.secrets`)
- **Analytics & UI:** `Pandas`, `Altair`, `Streamlit` (`1.68.0`)

## Repository Structure

```text
RAG-Answer-Quality-Lab/
├── data/
│   ├── raw/
│   │   ├── pdf/               # Original 12 educational PDF documents
│   │   └── txt/               # Original 12 educational plain-text documents
│   ├── processed/             # Extracted text, chunks, FAISS index, and retrieval report
│   ├── metadata.csv           # Source, URL, topic, and license log
│   └── dataset_report.md      # Phase 1 dataset verification summary
├── src/
│   ├── config.py              # Paths and pipeline defaults
│   ├── text_cleaner.py        # Text normalization utilities (Phase 2)
│   ├── document_loader.py     # PDF/TXT extraction via PyMuPDF (Phase 2)
│   ├── chunking.py            # Configurable word-based chunking (Phase 3)
│   ├── embeddings.py          # Sentence Transformer embedding wrapper (Phase 4)
│   ├── vector_store.py        # Persistent FAISS index builder/loader (Phase 4)
│   ├── retriever.py           # Semantic retriever with Top-K and threshold (Phase 5)
│   ├── search.py              # CLI for semantic search (Phase 5)
│   ├── llm_client.py          # Configurable Gemini API client (Phase 6)
│   ├── rag_pipeline.py        # Context-grounded RAG pipeline (Phase 6)
│   └── ask.py                 # CLI for grounded question answering (Phase 6)
├── evaluation/
│   ├── test_questions.json    # 55 document-grounded ML evaluation questions (Phase 7)
│   ├── validate_dataset.py    # Evaluation dataset validator and stats generator (Phase 7)
│   ├── evaluate_retrieval.py  # Document-level Hit@K, MRR, and latency evaluator (Phase 8)
│   ├── evaluate_faithfulness.py # Claim-level grounding and refusal evaluator (Phase 8)
│   ├── run_evaluation.py      # Resumable CLI evaluation runner & CSV/JSON exporter (Phase 8)
│   ├── dataset_report.md      # Phase 7 dataset coverage and validation report
│   ├── rag_pipeline_report.md # Phase 6 RAG pipeline architecture & run report
│   ├── evaluation_report.md   # Phase 8 retrieval, comparison, and faithfulness report
│   └── results/               # Timestamped JSON and CSV evaluation run artifacts
├── app/
│   ├── streamlit_app.py       # 6-page dark-theme Streamlit dashboard (Phase 9)
│   └── dashboard_data.py      # Data loaders, filters, and metrics helpers (Phase 9)
├── .streamlit/
│   ├── config.toml            # Dark theme Streamlit defaults
│   └── secrets.toml.example   # Safe template for Streamlit Secrets (secrets.toml ignored)
├── tests/                     # Pytest test suite across Phases 2–9
├── .env.example               # Template for local GEMINI_API_KEY and GEMINI_MODEL
├── FINAL_PROJECT_REPORT.md    # End-to-end Phase 1–9 verification summary
├── README.md
├── requirements.txt
└── .gitignore
```

## Current Status

- **Phase 1 (Dataset Collection):** Completed — project structure initialized and 24 genuine educational Machine Learning documents (12 PDF, 12 TXT) collected and verified. See [data/dataset_report.md](data/dataset_report.md) and [data/metadata.csv](data/metadata.csv) for details.
- **Phase 2 (Document Processing):** Completed — extracted and cleaned text from all 24 documents (`104,070` words, `0` errors) into [data/processed/extracted_documents.json](data/processed/extracted_documents.json).
- **Phase 3 (Text Chunking):** Completed — deterministic word chunking (`chunk_size=500`, `chunk_overlap=50`) produced `242` chunks saved to [data/processed/chunks.json](data/processed/chunks.json).
- **Phase 4 & 5 (Vector Store & Semantic Retrieval):** Completed — Sentence Transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) indexed in FAISS with configurable Top-K, optional similarity threshold filtering, and CLI (`src.search`). See [data/processed/retrieval_report.md](data/processed/retrieval_report.md).
- **Phase 6 (Grounded RAG Answer Generation):** Completed — Gemini API integration (`gemini-3.5-flash-lite`, supporting `.env`, env vars, and `st.secrets`), citation-enforced pipeline (`src.rag_pipeline`, `src.ask`), verified live. See [evaluation/rag_pipeline_report.md](evaluation/rag_pipeline_report.md).
- **Phase 7 (Evaluation Dataset):** Completed — 55 verified evaluation records (50 answerable + 5 unanswerable) covering all 24 documents, validated by `evaluation.validate_dataset`. See [evaluation/dataset_report.md](evaluation/dataset_report.md).
- **Phase 8 (Evaluation Harness):** Completed — live retrieval & Gemini claim-level faithfulness evaluation across all 55 questions (`Hit@5=0.9800`, `MRR=0.8600`, `Avg Faithfulness=1.0`, `Refusal Accuracy=1.0`). See [evaluation/evaluation_report.md](evaluation/evaluation_report.md).
- **Phase 9 & Cloud Readiness:** Completed — 6-page dark-theme Streamlit UI (`app/streamlit_app.py`) verified on `http://localhost:8501` and configured for Streamlit Community Cloud (`requirements.txt`, relative POSIX paths, `242`-vector `faiss.index`, `st.secrets` support). See [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md).

## Environment Setup (Windows PowerShell)

Use a project-local `.venv` (recommended when Miniconda base lacks ML dependencies like `faiss-cpu` and `sentence-transformers`):

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To enable live Gemini answer generation in Phase 6, copy `.env.example` to `.env` (never commit `.env`) and set your key:

```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_actual_key>
```

## How Semantic Retrieval Works

1. Processed document chunks in `data/processed/chunks.json` are embedded using `sentence-transformers/all-MiniLM-L6-v2` and L2-normalized.
2. Normalized vectors are stored in a FAISS `IndexFlatIP` index so inner product equals cosine similarity.
3. At query time, `SemanticRetriever` embeds and normalizes the user question, searches the persisted FAISS index (`data/processed/faiss.index`), maps vector IDs back to `data/processed/chunk_metadata.json`, and returns Top-K chunks ranked by descending similarity score.
4. An optional `similarity_threshold` filters low-similarity chunks (`None` by default); similarity scores are treated as relative geometric closeness rather than calibrated confidence probabilities.

### Build or Regenerate Excluded Artifacts (`.gitignore`)

`.gitignore` excludes `.venv/`, `.env`, `.env.*` (keeping `.env.example`), `secrets.toml`, `.streamlit/secrets.toml`, `*.key`, `*.pem`, `.pytest_cache/`, temporary files, and large model weight files (`*.bin`, `*.safetensors`, `*.pt`, `.huggingface/`, `models/`), while keeping `data/processed/faiss.index` (~363 KB, 242 vectors) tracked for zero-build Streamlit Community Cloud startup. To regenerate processed artifacts from scratch:

```powershell
.\.venv\Scripts\python.exe -m src.document_loader
.\.venv\Scripts\python.exe -m src.chunking
.\.venv\Scripts\python.exe -m src.vector_store
```

### Launch the Streamlit Dashboard (Local)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### Deploy to Streamlit Community Cloud

1. Push the repository to GitHub (verify `.env` and `.streamlit/secrets.toml` are untracked via `.gitignore`, while `data/processed/faiss.index` and `data/processed/chunk_metadata.json` are included).
2. In Streamlit Community Cloud, set **Main file path** to `app/streamlit_app.py`.
3. Under **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

Open `http://localhost:8501` locally (or your Cloud URL) to access all 6 views (`Project Overview`, `Ask AI`, `Retrieval Explorer`, `Evaluation Dashboard`, `Dataset Explorer`, and `About Project`). Note: dashboard screenshots were not captured in headless CLI verification.

### Run Semantic Search Queries & Configure Top-K

```powershell
.\.venv\Scripts\python.exe -m src.search --query "What is supervised learning?" --top-k 3
.\.venv\Scripts\python.exe -m src.search --query "Explain overfitting" --top-k 5
.\.venv\Scripts\python.exe -m src.search --query "What is K-fold cross validation?" --top-k 3 --threshold 0.30
```

## Grounded RAG Question Answering

```powershell
.\.venv\Scripts\python.exe -m src.ask --question "What is supervised learning?" --top-k 3
.\.venv\Scripts\python.exe -m src.ask --question "Explain overfitting in machine learning." --top-k 5 --show-context
```

## Evaluation Dataset (Phase 7)

### Purpose

`evaluation/test_questions.json` provides a fixed, verifiable ground-truth benchmark to measure Retrieval Hit-Rate and Answer Faithfulness in Phase 8 without relying on synthetic or unverified answers.

### Question Format

Each record in `evaluation/test_questions.json` follows this schema:

```json
{
  "question_id": "Q001",
  "question": "What is supervised learning?",
  "topic": "Supervised Learning",
  "difficulty": "easy",
  "expected_source_documents": ["google_intro_supervised_learning.txt"],
  "reference_answer": "...",
  "answerable": true
}
```

### Ground Truth Methodology

- Every `expected_source_documents` entry was verified directly against the 24 raw educational PDF and TXT files in `data/raw/`.
- Reference answers summarize only facts explicitly present in the cited source documents (including multi-document synthesis where marked `hard`), avoiding unsupported claims or fabricated citations.
- Unanswerable questions (`answerable: false`, `expected_source_documents: []`) target topics outside the ML corpus to test insufficient-context refusal.

### Validate the Dataset

```powershell
.\.venv\Scripts\python.exe -m evaluation.validate_dataset
```

### Dataset Statistics

- **Total questions:** `55`
- **Answerable questions:** `50` (`easy`: `20`, `medium`: `20`, `hard`: `10`)
- **Unanswerable questions:** `5`
- **Corpus coverage:** `24 / 24` source documents covered (`0` uncovered)

## Evaluation Harness (Phase 8)

### Evaluation Architecture

The evaluation harness separates retrieval quality from answer grounding:

1. **`evaluation/evaluate_retrieval.py`**: Evaluates document-level matching between `expected_source_documents` and the retrieved chunk filenames (`Hit@1`, `Hit@3`, `Hit@5`, `MRR`, latency). Unanswerable questions are excluded from standard Hit-Rate / MRR and tracked separately.
2. **`evaluation/evaluate_faithfulness.py`**: Uses a dedicated LLM auditor prompt (separate from generation) to decompose each generated answer into atomic factual claims (`supported`, `unsupported`, `uncertain`) verified strictly against retrieved context, plus unanswerable refusal checks.
3. **`evaluation/run_evaluation.py`**: Orchestrates `retrieval` and `full` runs, saves non-overwriting timestamped `.json` and `.csv` artifacts inside `evaluation/results/`, and checkpoints after every question to support `--resume`.

### Metric Definitions and Formulas

- **Hit@K (Document-Level):** `1` if at least one `expected_source_documents` entry appears in the top `K` retrieved chunks; `0` otherwise.
- **Retrieval Hit-Rate:**
  `Hit-Rate = Successful queries / Total evaluated answerable queries`
- **Mean Reciprocal Rank (MRR):**
  `MRR = (1 / N) * sum_i (1 / rank_i)`, where `rank_i` is the 1-based rank of the first relevant retrieved chunk (`0` if absent in Top-K).
- **Faithfulness Score:**
  `Faithfulness = Supported claims / (Supported claims + Unsupported claims + Uncertain claims)`
  - `uncertain` claims remain in the denominator so ambiguous statements conservatively lower the score while staying visible in claim breakdowns.
  - Answers with `0` atomic factual claims (empty outputs or standard refusals) are marked **Not Applicable** (`null`) instead of receiving an artificial `1.0`.
- **Unanswerable Question Metrics:**
  - `Refusal Accuracy` = fraction of unanswerable queries where the system refused cleanly without generating unsupported claims or inventing sources.
  - `Unsupported Answer Rate` = fraction of unanswerable queries where the system failed to refuse or produced unsupported claims.

### Evaluation Commands

```powershell
# Retrieval-only evaluation across all 55 questions (no LLM calls)
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval --top-k 5

# Compare Top-K = 1, 3, 5 on the same FAISS index
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval --compare-top-k 1 3 5

# Full RAG evaluation (requires GEMINI_API_KEY in .env)
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full --top-k 5 --limit 10
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full --top-k 5

# Resume an interrupted run from its checkpoint JSON
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full --top-k 5 --resume evaluation/results/<run_id>.json
```

### Results Directory Structure

Each run writes non-overwriting pairs in `evaluation/results/`:

- `run_<UTC_TIMESTAMP>_<id>.json` — full run config, aggregate retrieval/faithfulness metrics, unanswerable summary, and per-question claim records.
- `run_<UTC_TIMESTAMP>_<id>.csv` — flat tabular export with question IDs, sources, similarity scores, Hit@1/3/5, RR, claims, faithfulness score, latencies, and error status.
- `topk_comparison_<UTC_TIMESTAMP>_<id>.json` — Top-K = 1, 3, 5 retrieval comparison output.

### Actual Evaluation Results (`55` Questions)

From [evaluation/evaluation_report.md](evaluation/evaluation_report.md) (`run_20261220T043938Z_0e6bc5.json` live full RAG + faithfulness run, `50` answerable + `5` unanswerable, `0` errors):

| Setting / Metric | Observed Value |
| :--- | :---: |
| `Hit@1` / `Hit@3` / `Hit@5` | `0.7800` / `0.9400` / `0.9800` (`49 / 50`) |
| `MRR` | `0.8600` |
| `Avg Retrieval Latency` / `Avg Generation Latency` | `67.73 ms` (`15.32–16.72 ms` warm Top-3/5) / `1.4921 s` |
| `Average Faithfulness` (43 applicable answered queries) | `1.0000` (`233 / 233` supported claims, `0` unsupported, `0` uncertain) |
| `Answerable Refusals (Not Applicable)` | `7 / 50` (insufficient detail in Top-5 chunks -> honest refusal) |
| `Unanswerable Refusal Accuracy` (`5 / 5`) | `1.0000` (`0.0` unsupported answer rate, `0.0` invented sources) |
| `Top-K = 1` / `3` / `5` Retrieval Hit-Rate | `0.7800` / `0.9400` / `0.9800` (`MRR`: `0.7800` / `0.8500` / `0.8600`) |

### Interpreting Scores & Known Limitations

- **Retrieval Hit-Rate vs. Answer Faithfulness:** High `Hit@K` means the retriever surfaced relevant source documents, whereas high `Faithfulness` means the LLM stuck strictly to the retrieved chunks (an answer can be faithful to irrelevant context or unfaithful even when retrieval succeeded).
- **Similarity Scores:** FAISS inner-product values on normalized `all-MiniLM-L6-v2` embeddings measure geometric closeness, not calibrated probabilities (even unanswerable queries averaged `0.3025` top-1 similarity).
- **Chunking & Granularity:** Fixed 500-word chunks with 50-word overlap can split cross-paragraph definitions or dense formulas from CS229 PDFs across chunk boundaries.
- **LLM Auditor Dependence:** Live RAG generation and automated claim verification require a configured `GEMINI_API_KEY`.

### Future Improvements

- Hybrid sparse (BM25) + dense (FAISS) retrieval and cross-encoder re-ranking to lift `Hit@1` on equation-heavy CS229 topics.
- Similarity-threshold calibration curve over unanswerable vs. answerable distributions to gate out-of-scope queries before generation.
- Batch live Gemini evaluation once `GEMINI_API_KEY` is provisioned to populate claim-level faithfulness charts.

### References & Dataset Attribution

All 24 original educational documents are preserved in `data/raw/` with exact source names, URLs, and licenses logged in [data/metadata.csv](data/metadata.csv):
- **Stanford CS229 Lecture Notes** (`12` PDFs) — educational use with attribution.
- **Google Machine Learning Crash Course** (`6` TXT guides) — licensed under Creative Commons / Apache 2.0 per Google MLCC attribution headers.
- **Scikit-learn Official Documentation** (`6` TXT guides) — BSD-3-Clause license.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
