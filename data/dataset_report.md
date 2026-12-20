# Phase 1 Dataset Verification Report

**Project:** RAG Answer Quality Lab (UrSpayce AI Labs)  
**Date Verified:** 2026-12-10 (Re-verified after CSV quoting fix: 2026-12-10)  
**Metadata Log:** [data/metadata.csv](metadata.csv)

---

## 1. Dataset Summary Counts

- **Total PDF documents:** 12 (`data/raw/pdf/`)
- **Total TXT documents:** 12 (`data/raw/txt/`)
- **Total unique documents:** 24 (verified via SHA-256 hash check)

---

## 2. Quality & Integrity Checks

| Check | Result | Details |
| :--- | :--- | :--- |
| File existence & tracking | **Passed** | All 24 files listed in `data/metadata.csv` exist on disk; 0 untracked files in `data/raw/`. |
| Non-empty content | **Passed** | 0 empty files. PDFs range from 74,687 bytes to 883,532 bytes; TXTs range from 7,537 bytes to 119,415 bytes. |
| PDF text selectability | **Passed** | All 12 PDFs have valid `%PDF-` headers and were verified via rendering and text extraction as typed/selectable course notes and slides (no scanned image-only PDFs). |
| TXT cleanliness | **Passed** | All 12 TXT files contain clean UTF-8 educational text extracted from main article bodies with attribution headers (`Title`, `Source`, `URL`, `License`) and 0 HTML/script artifacts. |
| Duplicate documents | **None (0)** | All 24 files have unique SHA-256 hashes; all 24 `doc_id` values and all 24 `filename` values in `data/metadata.csv` are unique. |
| Failed or unreadable documents | **None (0)** | All 24 documents are readable and ready for Phase 2 extraction. |
| CSV schema & missing metadata | **Passed (0 errors)** | Corrected CSV quoting on `doc_12`, `doc_18`, and `doc_24` (commas inside `topic` fields). Strict `TextFieldParser` validation confirmed all 24 records have exactly 9 columns and 0 empty fields. |

---

## 3. Licence Concerns & Attribution Notes

1. **Google Machine Learning Education / Crash Course (6 TXT files):**
   - Explicitly licensed under **Creative Commons Attribution 4.0 (CC BY 4.0)**. Attribution (`Title`, `Source`, `URL`, `License`) is preserved at the top of each `.txt` file and in `data/metadata.csv`.
2. **scikit-learn Official User Guide (6 TXT files):**
   - Explicitly licensed under the **BSD 3-Clause License**. Attribution is preserved at the top of each `.txt` file and in `data/metadata.csv`.
3. **Stanford CS229 Course Materials (12 PDF files):**
   - Downloaded directly from publicly hosted Stanford CS229 course pages (`https://cs229.stanford.edu/`) without bypassing any authentication or paywall.
   - **Licence concern to note:** These PDF files do **not** include an explicit open-source or Creative Commons license statement inside the documents. Accordingly, they are recorded transparently in `data/metadata.csv` as `"Stanford CS229 Public Course Material (no explicit open-source license stated; educational use with attribution)"`. If you plan to redistribute the raw PDFs publicly outside academic/evaluation use, review Stanford CS229's redistribution permissions or keep raw third-party PDFs out of public redistribution if required. (Note: `Decision_Trees_CS229.pdf` from Spring 2021 was selected instead of Fall 2021 slides marked with explicit individual copyright notices.)

---

## 4. Topic Coverage Matrix (20 Required Topics)

| # | Topic | Primary Document(s) |
| :--- | :--- | :--- |
| 1 | Introduction to Machine Learning | `google_intro_what_is_ml.txt`, `cs229_learning_theory.pdf` |
| 2 | Supervised Learning | `google_intro_supervised_learning.txt`, `cs229_supervised_learning_linear_regression.pdf` |
| 3 | Unsupervised Learning | `cs229_kmeans_clustering.pdf`, `cs229_pca_unsupervised.pdf`, `sklearn_clustering.txt` |
| 4 | Linear Regression | `cs229_supervised_learning_linear_regression.pdf` |
| 5 | Logistic Regression | `cs229_supervised_learning_linear_regression.pdf` |
| 6 | Classification | `cs229_generative_learning_algorithms.pdf`, `google_mlcc_thresholding_confusion_matrix.txt` |
| 7 | Decision Trees | `cs229_decision_trees.pdf` |
| 8 | Random Forest | `cs229_ensembling_random_forest.pdf`, `cs229_decision_trees.pdf` |
| 9 | K-Nearest Neighbors | `sklearn_nearest_neighbors.txt` |
| 10 | Support Vector Machines | `cs229_support_vector_machines.pdf` |
| 11 | Neural Networks | `cs229_deep_learning_neural_networks.pdf` |
| 12 | Clustering | `cs229_kmeans_clustering.pdf`, `sklearn_clustering.txt` |
| 13 | Data Preprocessing | `sklearn_preprocessing.txt` |
| 14 | Feature Engineering | `sklearn_feature_selection.txt`, `cs229_pca_unsupervised.pdf`, `cs229_regularization_model_selection.pdf` |
| 15 | Train-Test Split | `google_mlcc_dividing_datasets.txt`, `sklearn_cross_validation.txt` |
| 16 | Cross Validation | `sklearn_cross_validation.txt`, `cs229_regularization_model_selection.pdf` |
| 17 | Overfitting and Underfitting | `google_mlcc_overfitting.txt`, `cs229_bias_variance_overfitting.pdf`, `cs229_learning_theory.pdf` |
| 18 | Confusion Matrix | `google_mlcc_thresholding_confusion_matrix.txt`, `cs229_evaluation_metrics.pdf`, `sklearn_model_evaluation.txt` |
| 19 | Accuracy, Precision and Recall | `google_mlcc_accuracy_precision_recall.txt`, `cs229_evaluation_metrics.pdf`, `sklearn_model_evaluation.txt` |
| 20 | Model Evaluation Metrics | `sklearn_model_evaluation.txt`, `cs229_evaluation_metrics.pdf` |

---

## 5. Final Dataset Readiness Status

**READY FOR PHASE 2 (Document Processing)**

All 24 unique educational documents (12 PDFs + 12 TXTs) are organized, verified, non-empty, non-duplicated, and fully logged with accurate source URLs and transparent licensing notes.
