# Final Project Report — RAG Answer Quality Lab

**Organization:** UrSpayce AI Labs  
**Project Title:** RAG Answer Quality Lab  
**Runtime Environment:** Windows 11, PowerShell, Python `3.13.13` (project `.venv`), Streamlit `1.68.0`  

---

## 1. Completed Phases

| Phase | Scope | Status | Key Deliverables |
| :---: | :--- | :---: | :--- |
| Phase 1 | Dataset Collection & Metadata Verification | Completed | `data/raw/` (12 PDFs, 12 TXTs), [data/metadata.csv](data/metadata.csv), [data/dataset_report.md](data/dataset_report.md) |
| Phase 2 | Document Processing & Text Cleaning | Completed | [src/document_loader.py](src/document_loader.py), [src/text_cleaner.py](src/text_cleaner.py), `data/processed/extracted_documents.json` |
| Phase 3 | Deterministic Word Chunking | Completed | [src/chunking.py](src/chunking.py), `data/processed/chunks.json` (`242` chunks) |
| Phase 4 | Embeddings & FAISS Vector Store | Completed | [src/embeddings.py](src/embeddings.py), [src/vector_store.py](src/vector_store.py), `data/processed/faiss.index` |
| Phase 5 | Semantic Retrieval & CLI | Completed | [src/retriever.py](src/retriever.py), [src/search.py](src/search.py), [data/processed/retrieval_report.md](data/processed/retrieval_report.md) |
| Phase 6 | Grounded RAG Pipeline & CLI | Completed (Live verified) | [src/llm_client.py](src/llm_client.py), [src/rag_pipeline.py](src/rag_pipeline.py), [src/ask.py](src/ask.py), [evaluation/rag_pipeline_report.md](evaluation/rag_pipeline_report.md) |
| Phase 7 | Grounded Evaluation Dataset | Completed | [evaluation/test_questions.json](evaluation/test_questions.json) (`55` records), [evaluation/validate_dataset.py](evaluation/validate_dataset.py), [evaluation/dataset_report.md](evaluation/dataset_report.md) |
| Phase 8 | Evaluation Harness & Reports | Completed (Live Retrieval + Faithfulness) | [evaluation/evaluate_retrieval.py](evaluation/evaluate_retrieval.py), [evaluation/evaluate_faithfulness.py](evaluation/evaluate_faithfulness.py), [evaluation/run_evaluation.py](evaluation/run_evaluation.py), [evaluation/evaluation_report.md](evaluation/evaluation_report.md) |
| Phase 9 | Streamlit Dashboard & Cloud Integration | Completed | [app/streamlit_app.py](app/streamlit_app.py), [app/dashboard_data.py](app/dashboard_data.py), [.streamlit/config.toml](.streamlit/config.toml), [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example), [README.md](README.md) |

---

## 2. Final Architecture

```text
Raw Documents (12 PDF, 12 TXT)
    └─► Document Loader (PyMuPDF + Cleaner) ─► extracted_documents.json (24 docs, 104,070 words)
            └─► Word Chunker (500 words, 50 overlap) ─► chunks.json (242 chunks)
                    └─► SentenceTransformer (all-MiniLM-L6-v2, L2-normalized)
                            └─► FAISS IndexFlatIP (data/processed/faiss.index)
                                    ├─► SemanticRetriever (src/retriever.py)
                                    │       ├─► Grounded RAG (src/rag_pipeline.py -> Gemini API)
                                    │       └─► Evaluation Harness (evaluation/run_evaluation.py)
                                    └─► Streamlit Dashboard (app/streamlit_app.py -> localhost:8501)
```

---

## 3. Dataset Statistics (Verified)

- **Original Educational Documents:** `24` (`12` PDFs from Stanford CS229, `12` plain-text guides from Google ML Crash Course and Scikit-learn documentation).
- **Extracted Words / Characters:** `104,070` words / `614,078` characters (`0` extraction errors; `223 / 226` PDF pages contained selectable text).
- **Processed Chunks:** `242` chunks (`chunk_size = 500` words, `chunk_overlap = 50` words; min `53`, avg `475.08`, max `500` words).
- **Persisted Vector Index:** `242` 384-dimensional float32 vectors in FAISS `IndexFlatIP`.
- **Evaluation Benchmark (`evaluation/test_questions.json`):** `55` total questions (`50` answerable [`20` easy, `20` medium, `10` hard] + `5` unanswerable out-of-scope questions), covering `24 / 24` corpus documents (`0` uncovered).

---

## 4. Actual Retrieval & Top-K Metrics

Evaluated across the complete `55`-question dataset (`run_20261219T181933Z_e3b522.json`, `50` answerable evaluated for Hit-Rate / MRR, `5` unanswerable separated):

| Metric | Observed Result |
| :--- | :---: |
| Hit@1 | `0.7800` (`39 / 50`) |
| Hit@3 | `0.9400` (`47 / 50`) |
| Hit@5 | `0.9800` (`49 / 50`) |
| Mean Reciprocal Rank (MRR) | `0.8600` |
| Avg Retrieval Latency (Cold + Full Run) | `37.99 ms` |
| Top-1 Similarity (Unanswerable Queries, Avg / Max) | `0.3025` / `0.3870` |

### Top-K Comparison (`topk_comparison_run_20261219T182012Z_7a1851.json`)

| Top-K | Hit-Rate | MRR | Avg Retrieval Latency |
| :---: | :---: | :---: | :---: |
| 1 | `0.7800` | `0.7800` | `32.92 ms` |
| 3 | `0.9400` | `0.8500` | `15.32 ms` |
| 5 | `0.9800` | `0.8600` | `16.72 ms` |

---

## 5. Answer Faithfulness & Unanswerable Metrics (`run_20261220T043938Z_0e6bc5.json`)

- **Live Full RAG Evaluation (`gemini-3.5-flash-lite`, `55` questions, `0` errors):**
  - **Applicable Answers Scored:** `43 / 50` answerable queries (`Average Faithfulness = 1.0000`, `233 / 233` atomic factual claims supported, `0` unsupported, `0` uncertain).
  - **Not Applicable Answerable Refusals:** `7 / 50` (`Q009`, `Q030`, `Q032`, `Q037`, `Q042`, `Q047`, `Q049` returned strict insufficient-context refusals when exact sub-chunk details fell outside Top-5 chunks).
  - **Average Generation Latency / Evaluation Latency:** `1.4921 s` / `1.5888 s`.
  - **Unanswerable Refusal Accuracy:** `1.0000` (`5 / 5` clean refusals; `0.0` unsupported answer rate; `0.0` invented sources rate).
- **Automated Unit Testing:** `tests/test_evaluate_faithfulness.py`, `tests/test_evaluation_runner.py`, `tests/test_rag_pipeline.py`, and `tests/test_llm_client.py` (including `st.secrets` fallback and live Gemini test) verify mocked and live execution cleanly.

---

## 6. Test & Execution Results

- **Evaluation Dataset Validation (`python -m evaluation.validate_dataset`):** `PASSED` (`55` questions, `24 / 24` docs covered).
- **Pytest Suite (`python -m pytest -v`):** Executed with live `GEMINI_API_KEY` and `st.secrets` tests (latest full run results reported in final verification output).
- **CLI Smoke Tests:**
  - `python -m src.search --query "What is supervised learning?" --top-k 3`: passed (`59.34 ms`, Rank 1 `google_intro_supervised_learning.txt`, score `0.6279`).
  - `python -m src.search --query "Explain overfitting" --top-k 5`: passed (`53.74 ms`, Rank 1 `google_mlcc_overfitting.txt`, score `0.7567`).
  - `python -m src.ask --question "What is supervised learning?" --top-k 3`: live grounded answer generated via `gemini-3.5-flash-lite` (`Retrieval Latency: 0.0342 s`, `Generation Latency: 2.1578 s`, `[S1][S2][S3]` citations).
- **Streamlit Dashboard Smoke Test (`AppTest` across all 6 pages):** `Project Overview`, `Ask AI`, `Retrieval Explorer`, `Evaluation Dashboard`, `Dataset Explorer`, and `About Project` all rendered with `0` exceptions.
- **Live HTTP Verification (`http://localhost:8501`):** Health endpoint `/_stcore/health` returned `200 ok`; root HTML `/` returned `200`.

---

## 7. Features Implemented

- **6-Page Dark-Theme Streamlit Dashboard (`app/streamlit_app.py`):**
  1. `Project Overview` (real counts + `"Not evaluated yet"` fallback + visual pipeline flow)
  2. `Ask AI` (example dataset questions, Top-K slider, grounded citations `[S1]..[Sk]`, latencies, expandable context, per-session history, error handling)
  3. `Retrieval Explorer` (vector-only search, similarity progress bars, probability caveat, full chunk expander)
  4. `Evaluation Dashboard` (run selector, metric cards, interactive Altair charts for Hit@K, topic breakdown, latency, faithfulness/claims/unanswerable metrics, filtered table + CSV download)
  5. `Dataset Explorer` (24-doc inventory merged with chunk counts & URL links, search & topic/format filters)
  6. `About Project` (architecture, stack, metric formulas, limitations)
- **Resumable Evaluation Harness:** Incremental JSON + CSV checkpointing after each question and `--resume` recovery.
- **Offline Model Cache Optimization (`src/embeddings.py`):** Tries `local_files_only=True` before network Hub checks so CLI/UI queries load locally cached `all-MiniLM-L6-v2` in ~1–2 seconds instead of stalling on Hub metadata checks.

---

## 8. Key Files Created / Modified (Phases 2–9)

- **Source Modules (`src/`):** `config.py`, `text_cleaner.py`, `document_loader.py`, `chunking.py`, `embeddings.py`, `vector_store.py`, `retriever.py`, `search.py`, `llm_client.py`, `rag_pipeline.py`, `ask.py`
- **Evaluation (`evaluation/`):** `test_questions.json`, `validate_dataset.py`, `evaluate_retrieval.py`, `evaluate_faithfulness.py`, `run_evaluation.py`, `report_generator.py`, `dataset_report.md`, `rag_pipeline_report.md`, `evaluation_report.md`, `results/*.json`, `results/*.csv`
- **Dashboard (`app/` & `.streamlit/`):** `app/streamlit_app.py`, `app/dashboard_data.py`, `.streamlit/config.toml`
- **Tests (`tests/`):** `test_text_cleaner.py`, `test_document_loader.py`, `test_chunking.py`, `test_vector_store.py`, `test_retriever.py`, `test_llm_client.py`, `test_rag_pipeline.py`, `test_evaluation_dataset.py`, `test_evaluate_retrieval.py`, `test_evaluate_faithfulness.py`, `test_evaluation_runner.py`, `test_dashboard.py`
- **Project Root:** `README.md`, `requirements.txt`, `.env.example`, `.gitignore`, `FINAL_PROJECT_REPORT.md`

---

## 9. Known Limitations

1. **Gemini Free-Tier Rate Limits (15 RPM):** Batch `--mode full` evaluation requires inter-request delays (`--delay 5.0`) or `--resume` checkpoint recovery on Free Tier keys.
2. **Dense-Only Mathematical Retrieval:** Equations and symbols in CS229 PDFs occasionally rank lower than high-level Scikit-learn prose summaries (e.g., `Q013` confusion matrix miss at Top-5) and `7 / 50` granular questions missed exact sub-chunks at Top-5.
3. **Uncalibrated Cosine Scores:** Even out-of-scope queries return non-zero similarities (`0.3025` average top score), requiring threshold tuning or LLM refusal instructions.

---

## 10. GitHub & Streamlit Community Cloud Readiness

- `.gitignore` excludes `.venv/`, `.env`, `.env.*` (keeping `.env.example`), `secrets.toml`, `.streamlit/secrets.toml`, `*.key`, `*.pem`, `__pycache__/`, `.pytest_cache/`, temporary files, and large model weight binaries (`*.bin`, `*.safetensors`, `*.pt`, `.huggingface/`, `models/`), while preserving `data/processed/faiss.index` (~363 KB, `242` vectors) so Streamlit Community Cloud starts with the prebuilt vector index ready.
- All Python paths resolve via `pathlib.Path` relative to `PROJECT_ROOT`, and `src/llm_client.py` supports both `.env`/environment variables and Streamlit `st.secrets`.
- **Entry Point:** `app/streamlit_app.py` (see `.streamlit/secrets.toml.example` for Cloud Secrets setup).

### Reproduce From Clean Clone (Windows PowerShell)

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.document_loader
.\.venv\Scripts\python.exe -m src.chunking
.\.venv\Scripts\python.exe -m src.vector_store
.\.venv\Scripts\python.exe -m evaluation.validate_dataset
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval --top-k 5
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
