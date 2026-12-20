# Phase 8 Evaluation Report — RAG Answer Quality Lab

**Run ID:** `run_20261220T043938Z_0e6bc5`  
**Timestamp (UTC):** `2026-12-20T04:39:38.559585+00:00`  
**Evaluation Mode:** `full`  
**Source Artifact:** [results/run_20261220T043938Z_0e6bc5.json](results/run_20261220T043938Z_0e6bc5.json)  

## 1. Evaluation Methodology

- **Document-Level Retrieval Evaluation:** A query counts as a hit at rank `K` (`Hit@K = 1`) when at least one filename in `expected_source_documents` appears among the top `K` retrieved chunks (`source_filename`). Duplicate chunks from the same document do not inflate Hit-Rate or MRR.
- **Exclusion of Unanswerable Queries:** Out-of-scope (`answerable: false`) questions have empty expected sources and are excluded from `Hit@1`, `Hit@3`, `Hit@5`, and `MRR`, then analyzed separately.
- **Claim-Level Faithfulness Rubric:** Answers are decomposed into atomic factual claims verified strictly against the retrieved `<context_data>` (`supported`, `unsupported`, `uncertain`). `Faithfulness = supported / (supported + unsupported + uncertain)`. Answers with 0 factual claims (empty outputs or refusals) are marked Not Applicable rather than `1.0`.

## 2. Dataset Size & Model Configuration

- **Total Questions:** 55
- **Answerable Questions Evaluated:** 50
- **Unanswerable Questions Separated:** 5
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Configured Top-K:** `5`
- **Similarity Threshold:** `None`
- **Generator Model:** `gemini-3.5-flash-lite`
- **Evaluator Model:** `gemini-3.5-flash-lite`

## 3. Retrieval Metrics Summary

| Metric | Value |
| :--- | :---: |
| Successful Queries (Top-5) | 49 / 50 |
| Hit@1 | 0.7800 |
| Hit@3 | 0.9400 |
| Hit@5 | 0.9800 |
| Mean Reciprocal Rank (MRR) | 0.8600 |
| Avg Retrieval Latency (ms) | 67.73 |
| Min / Max Latency (ms) | 11.60 / 1023.69 |

### Chart: Hit@1, Hit@3, and Hit@5

```mermaid
xychart-beta
    title "Retrieval Hit-Rate by Cutoff (Answerable Queries)"
    x-axis ["Hit@1", "Hit@3", "Hit@5", "MRR"]
    y-axis "Score" 0 --> 1
    bar [0.7800, 0.9400, 0.9800, 0.8600]
```

```text
Hit@1 | ████████████████░░░░ | 0.7800
Hit@3 | ███████████████████░ | 0.9400
Hit@5 | ████████████████████ | 0.9800
MRR   | █████████████████░░░ | 0.8600
```

### Difficulty Breakdown

| Difficulty | Count | Hit@1 | Hit@3 | Hit@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| easy | 20 | 0.8000 | 0.9000 | 0.9500 | 0.8625 |
| medium | 20 | 0.7000 | 0.9500 | 1.0000 | 0.8208 |
| hard | 10 | 0.9000 | 1.0000 | 1.0000 | 0.9333 |

### Chart: Topic-Wise Retrieval Performance (Hit@5 & MRR)

```mermaid
xychart-beta
    title "Topic-Wise Hit@5 Performance"
    x-axis ["Model Evaluation", "Gradient Descent", "Logistic Regression", "Linear Regression", "Regularization", "Clustering", "Feature Engineering", "Classification", "Cross Validation", "Data Preprocessing", "Decision Trees", "K-Nearest Neighbors", "Machine Learning Fundamentals", "Neural Networks", "Overfitting and Underfitting", "Random Forest", "Supervised Learning", "Support Vector Machines", "Train-Test Split", "Unsupervised Learning"]
    y-axis "Hit@5" 0 --> 1
    bar [0.8000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000]
```

| Topic | Queries | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) | Visual (Hit@5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Model Evaluation | 5 | 0.4000 | 0.8000 | 0.8000 | 0.6000 | 43.50 | `██████████░░` |
| Gradient Descent | 1 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 23.90 | `████████████` |
| Logistic Regression | 1 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 1023.69 | `████████████` |
| Linear Regression | 2 | 0.5000 | 1.0000 | 1.0000 | 0.6667 | 33.47 | `████████████` |
| Regularization | 2 | 0.5000 | 1.0000 | 1.0000 | 0.6667 | 25.01 | `████████████` |
| Clustering | 3 | 0.6667 | 0.6667 | 1.0000 | 0.7500 | 39.08 | `████████████` |
| Feature Engineering | 5 | 0.6000 | 1.0000 | 1.0000 | 0.7667 | 41.25 | `████████████` |
| Classification | 4 | 0.7500 | 0.7500 | 1.0000 | 0.8125 | 162.72 | `████████████` |
| Cross Validation | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 48.67 | `████████████` |
| Data Preprocessing | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 36.45 | `████████████` |
| Decision Trees | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 77.05 | `████████████` |
| K-Nearest Neighbors | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 31.16 | `████████████` |
| Machine Learning Fundamentals | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 25.33 | `████████████` |
| Neural Networks | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 34.49 | `████████████` |
| Overfitting and Underfitting | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 61.04 | `████████████` |
| Random Forest | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 25.10 | `████████████` |
| Supervised Learning | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 18.54 | `████████████` |
| Support Vector Machines | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 34.03 | `████████████` |
| Train-Test Split | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 31.45 | `████████████` |
| Unsupervised Learning | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 46.41 | `████████████` |

### Chart: Retrieval Latency Summary

- **Min Latency:** 11.60 ms
- **Median Latency:** 31.45 ms
- **Average Latency:** 70.63 ms
- **Max Latency:** 1023.69 ms

## 4. Top-K Comparison Experiment (K = 1, 3, 5)

| Top-K | Hit-Rate | MRR | Avg Retrieval Latency (ms) | Avg Faithfulness |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.7800 | 0.7800 | 32.92 | Not evaluated (retrieval-only) |
| 3 | 0.9400 | 0.8500 | 15.32 | Not evaluated (retrieval-only) |
| 5 | 0.9800 | 0.8600 | 16.72 | Not evaluated (retrieval-only) |

```mermaid
xychart-beta
    title "Retrieval Latency Across Top-K Settings (ms)"
    x-axis ["Top-1", "Top-3", "Top-5"]
    y-axis "Avg Latency (ms)" 0 --> 41.14
    bar [32.92, 15.32, 16.72]
```

```mermaid
xychart-beta
    title "Retrieval Hit-Rate Across Top-K Settings"
    x-axis ["Top-1", "Top-3", "Top-5"]
    y-axis "Hit-Rate" 0 --> 1
    bar [0.7800, 0.9400, 0.9800]
```

> Note: Higher Top-K increases candidate recall (`Hit-Rate`) at the cost of injecting more distracting chunks into the LLM prompt; higher Top-K does not automatically yield better or more faithful answers.

## 5. Answer Faithfulness & Unanswerable Evaluation

| Metric | Value |
| :--- | :---: |
| Applicable Answers Scored | 43 (Not Applicable: 7) |
| Average Faithfulness Score | 1.0 |
| Supported / Unsupported / Uncertain Claims | 233 / 0 / 0 |
| Avg Generation Latency (s) | 1.4921 |
| Avg Evaluation Latency (s) | 1.5888 |
| Unanswerable Refusal Accuracy | 1.0 (5/5) |
| Unanswerable Unsupported Answer Rate | 0.0 |
| Unanswerable Invented Source Rate | 0.0 |

### Chart: Faithfulness Score Distribution

```mermaid
xychart-beta
    title "Faithfulness Score Bucket Distribution"
    x-axis ["<0.50", "0.50-0.79", "0.80-0.99", "1.00"]
    y-axis "Answers" 0 --> 43
    bar [0, 0, 0, 43]
```

## 6. Top Failure / Low-Rank Cases

| Question ID | Topic | Hit@5 | RR | Expected Source(s) | Top Retrieved Source(s) | Top Sim |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| `Q013` | Model Evaluation | 0 | 0.000 | `google_mlcc_thresholding_confusion_matrix.txt, cs229_evaluation_metrics.pdf` | `sklearn_model_evaluation.txt, sklearn_clustering.txt` | 0.489 |
| `Q008` | Classification | 1 | 0.250 | `google_intro_what_is_ml.txt, cs229_supervised_learning_linear_regression.pdf` | `sklearn_model_evaluation.txt, google_intro_what_is_ml.txt` | 0.5368 |
| `Q034` | Clustering | 1 | 0.250 | `cs229_kmeans_clustering.pdf` | `sklearn_clustering.txt, cs229_kmeans_clustering.pdf` | 0.6499 |
| `Q043` | Regularization | 1 | 0.333 | `cs229_regularization_model_selection.pdf` | `cs229_supervised_learning_linear_regression.pdf, cs229_regularization_model_selection.pdf, google_mlcc_overfitting.txt` | 0.4043 |
| `Q022` | Linear Regression | 1 | 0.333 | `cs229_supervised_learning_linear_regression.pdf` | `cs229_bias_variance_overfitting.pdf, sklearn_model_evaluation.txt, cs229_supervised_learning_linear_regression.pdf` | 0.4301 |

## 7. Actual Execution Statistics

- **Errors Encountered:** 0
- **Total Records Exported:** 55

## 8. Limitations & Recommendations

1. **Dense Embedding Surface Mismatch on Mathematical Notation:** CS229 PDFs contain equations and notation where compact MiniLM embeddings may rank high-level conceptual text higher than exact formula passages; hybrid BM25 + dense retrieval or formula-aware chunking is recommended.
2. **Similarity Score Calibration:** Cosine similarity scores on normalized vectors are uncalibrated geometric distances; even out-of-scope queries return non-zero cosine similarities (observed unanswerable avg top score: `0.3025`, max: `0.387`), requiring threshold tuning or model refusal gating.
3. **LLM Evaluation Dependency:** Live end-to-end generation and faithfulness scoring depend on external Gemini API access and quota.
