# Phase 5 Retrieval Report — RAG Answer Quality Lab

## 1. Retrieval Architecture

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional L2-normalized vectors, loaded via local cache fallback in `src/embeddings.py`).
- **Vector Index:** FAISS `IndexFlatIP` (`cosine_similarity_via_inner_product`) persisted at `data/processed/faiss.index`.
- **Total Indexed Chunks:** `242` (from all `24` verified ML PDF/TXT documents).
- **Retriever Module:** `SemanticRetriever` (`src/retriever.py`) with configurable `top_k` (default `3`), optional `similarity_threshold` (`None` by default), and CLI interface `src/search.py`.

## 2. Sample Query & Retrieval Results (10 Real ML Queries)

Observed outputs extracted from `evaluation/results/run_20261219T181933Z_e3b522.json` and live `python -m src.search` CLI checks:

| ID | Query | Answerable | Top-3 Retrieved Sources (`chunk_id` / similarity) | Latency (ms) |
| :--- | :--- | :---: | :--- | :---: |
| `Q001` | What is machine learning in basic terms? | Yes | 1. `google_intro_what_is_ml.txt` (`doc_13_chunk000`, `0.7003`)<br>2. `google_intro_supervised_learning.txt` (`doc_14_chunk000`, `0.5506`)<br>3. `cs229_deep_learning_neural_networks.pdf` (`doc_07_chunk007`, `0.5091`) | 51.69 |
| `Q002` | What is supervised learning and what are its two most common use cases? | Yes | 1. `google_intro_what_is_ml.txt` (`doc_13_chunk001`, `0.6388`)<br>2. `google_intro_supervised_learning.txt` (`doc_14_chunk000`, `0.6039`)<br>3. `google_intro_what_is_ml.txt` (`doc_13_chunk000`, `0.5855`) | 34.60 |
| `Q006` | What is the cost function minimized in ordinary least squares linear regression? | Yes | 1. `cs229_supervised_learning_linear_regression.pdf` (`doc_01_chunk003`, `0.4117`)<br>2. `cs229_bias_variance_overfitting.pdf` (`doc_06_chunk000`, `0.3668`)<br>3. `cs229_support_vector_machines.pdf` (`doc_03_chunk000`, `0.3527`) | 38.34 |
| `Q007` | What is the sigmoid (logistic) function used in logistic regression? | Yes | 1. `sklearn_model_evaluation.txt` (`doc_24_chunk017`, `0.4553`)<br>2. `cs229_supervised_learning_linear_regression.pdf` (`doc_01_chunk009`, `0.4182`)<br>3. `google_mlcc_thresholding_confusion_matrix.txt` (`doc_17_chunk000`, `0.4119`) | 34.82 |
| `Q013` | What are the four outcomes in a binary confusion matrix? | Yes | 1. `sklearn_model_evaluation.txt` (`doc_24_chunk010`, `0.4890`)<br>2. `sklearn_model_evaluation.txt` (`doc_24_chunk019`, `0.4831`)<br>3. `sklearn_clustering.txt` (`doc_20_chunk026`, `0.4771`) | 31.45 |
| `Q016` | What is the goal of the k-means clustering algorithm? | Yes | 1. `sklearn_clustering.txt` (`doc_20_chunk003`, `0.6883`)<br>2. `sklearn_clustering.txt` (`doc_20_chunk001`, `0.6632`)<br>3. `sklearn_clustering.txt` (`doc_20_chunk002`, `0.6532`) | 34.92 |
| `Q021` | How do batch gradient descent and stochastic gradient descent differ in linear regression? | Yes | 1. `cs229_deep_learning_neural_networks.pdf` (`doc_07_chunk001`, `0.5485`)<br>2. `cs229_supervised_learning_linear_regression.pdf` (`doc_01_chunk004`, `0.5250`)<br>3. `cs229_supervised_learning_linear_regression.pdf` (`doc_01_chunk003`, `0.5238`) | 36.50 |
| `Q026` | How does k-fold cross-validation work and why does it avoid wasting data compared to a fixed validation split? | Yes | 1. `sklearn_cross_validation.txt` (`doc_23_chunk001`, `0.6513`)<br>2. `cs229_regularization_model_selection.pdf` (`doc_05_chunk002`, `0.6066`)<br>3. `sklearn_cross_validation.txt` (`doc_23_chunk008`, `0.5968`) | 40.27 |
| `Q031` | What is greedy splitting in decision tree learning and what impurity losses are commonly used? | Yes | 1. `cs229_decision_trees.pdf` (`doc_08_chunk000`, `0.6617`)<br>2. `cs229_ensembling_random_forest.pdf` (`doc_09_chunk000`, `0.5077`)<br>3. `sklearn_feature_selection.txt` (`doc_22_chunk003`, `0.4577`) | 35.90 |
| `Q051` | How does Rotary Position Embedding (RoPE) encode token positions in Transformer self-attention? | No | 1. `sklearn_preprocessing.txt` (`doc_21_chunk013`, `0.2824`)<br>2. `cs229_support_vector_machines.pdf` (`doc_03_chunk007`, `0.2734`)<br>3. `cs229_deep_learning_neural_networks.pdf` (`doc_07_chunk007`, `0.2699`) | 40.35 |

## 3. Top-K Comparison (`K = 1, 3, 5`) across Full 50 Answerable Questions

Source: `evaluation/results/topk_comparison_run_20261219T182012Z_7a1851.json`

| Top-K | Hit-Rate | MRR | Avg Retrieval Latency (ms) |
| :---: | :---: | :---: | :---: |
| 1 | 0.7800 | 0.7800 | 32.92 |
| 3 | 0.9400 | 0.8500 | 15.32 |
| 5 | 0.9800 | 0.8600 | 16.72 |

## 4. Observed Limitations

1. Similarity scores are cosine inner products over normalized embeddings, not calibrated probabilities (e.g., out-of-scope query `Q051` still scores `0.2824`).
2. Multiple chunks from the same document can occupy Top-K slots (e.g., `Q016` returns three consecutive `sklearn_clustering.txt` chunks).
3. Mathematical notation extracted from CS229 PDFs yields slightly lower raw similarity scores (`~0.41`) than prose-rich HTML/TXT summaries (`~0.65–0.75`).

## 5. Verification & Test Status

- CLI verified (`src.search --query "What is supervised learning?" --top-k 3` -> `59.34 ms`; `--query "Explain overfitting" --top-k 5` -> `53.74 ms`).
- All 6 tests in `tests/test_retriever.py` (5 unit + `test_real_dataset_retriever_end_to_end`) passed.
