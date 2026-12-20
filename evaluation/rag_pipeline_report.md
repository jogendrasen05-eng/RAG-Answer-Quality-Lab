# Phase 6 RAG Pipeline Report — RAG Answer Quality Lab

## 1. Architecture & Components

- **Pipeline Flow:** `User Question` → `SemanticRetriever` (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`) → `construct_context_and_sources()` (`[S1]..[Sk]`) → `GeminiClient` (`google-genai`, configurable via `GEMINI_MODEL`, default `gemini-3.5-flash-lite`) → `validate_citations()` → Structured response.
- **Secret & Config Resolution:** `load_gemini_config()` in `src/llm_client.py` supports local `.env` (`python-dotenv`), process environment variables, and Streamlit Cloud Secrets (`st.secrets`), raising `LLMConfigurationError` when missing/placeholder without exposing keys.
- **Modules:** `src/llm_client.py`, `src/rag_pipeline.py`, `src/ask.py`.

## 2. Live API Execution Status

- **GEMINI_API_KEY Configured:** `True` (via local `.env`, excluded from Git).
- **Configured Model:** `gemini-3.5-flash-lite` (updated after verifying `gemini-2.5-flash` returns `404 NOT_FOUND` for new keys).
- **CLI Live Test (`python -m src.ask --question "What is supervised learning?" --top-k 3`):**
  - Retrieval Latency: `0.0342 s`
  - Generation Latency: `2.1578 s`
  - Total Latency: `2.2187 s`
  - Citations Returned: `[S1] google_intro_supervised_learning.txt` (`0.6279`), `[S2] google_intro_what_is_ml.txt` (`0.5974`), `[S3] google_intro_what_is_ml.txt` (`0.5715`).

## 3. Sample Experiment Results (`10` Queries, Including Out-of-Scope)

Recorded in `evaluation/results/rag_sample_results.json` from the live Phase 8 full run (`run_20261220T043938Z_0e6bc5.json`, `top_k=5`):
- **Overall Live Run (`55` queries):** `43 / 50` answerable queries produced grounded answers (`233 / 233` supported atomic claims, avg faithfulness `1.0`), `7 / 50` answerable queries returned strict insufficient-context refusals when exact sub-chunk details were outside Top-5, and `5 / 5` unanswerable queries refused cleanly (`refusal_accuracy = 1.0`, `unsupported_answer_rate = 0.0`).
- **Average Generation Latency:** `1.4921 s`

## 4. Automated Test Verification

- `tests/test_llm_client.py`: includes `test_streamlit_secrets_fallback_config` and live `test_live_gemini_api_optional`.
- `tests/test_rag_pipeline.py`: verifies context construction, citation validation, empty retrieval short-circuit, and integration with the persisted 242-vector FAISS index.
