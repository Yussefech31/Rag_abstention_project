# Knowing When Not to Answer: Abstention & Selective Prediction in Retrieval-Augmented QA

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/Transformers-4.57.1-FFD21E.svg)](https://huggingface.co/transformers/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**Authors:** Youssef Ech-Chahlaoui & Zouhair Fezzaz

---

## Table of Contents

- [Overview & Research Motivation](#overview--research-motivation)
- [Before vs. After Engineering Fixes](#before-vs-after-engineering-fixes)
- [Key Empirical Results (Held-Out Test Set)](#key-empirical-results-held-out-test-set)
- [System Architecture](#system-architecture)
- [Engineered Features (14 Inference-Available Signals)](#engineered-features-14-inference-available-signals)
- [Methodology & Experimental Rigor](#methodology--experimental-rigor)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Execution & Reproducibility](#execution--reproducibility)
- [Scientific Figures](#scientific-figures)
- [Remaining Limitations](#remaining-limitations)

---

## Overview & Research Motivation

Extractive QA models in **Retrieval-Augmented Generation (RAG)** pipelines often fail silently on unanswerable queries or poor retrievals: when a question cannot be answered from retrieved passages, naive pipelines still emit low-value guesses (`FAR = 100%`).

This repository implements and evaluates **selective prediction (abstention)** on SQuAD 2.0 using BM25 passage retrieval, logit-based span extraction with `deepset/roberta-base-squad2`, and three decision strategies:

1. **Always Answer (Baseline):** Emits the reader's best non-empty span (`100%` coverage, zero abstention).
2. **BM25 Threshold Heuristic:** Abstains when the top BM25 score falls below a validation-tuned cutoff ($\tau_{\text{BM25}} = 9.41$).
3. **Answerability Classifier:** Validation-selected gating model over 14 inference-available retrieval/reader signals, choosing the operating threshold ($\tau = 0.55$) on validation data to maximize coverage subject to $\text{FAR} \le 0.15$.

Every metric in this README comes directly from [`scripts/run_experiments.py`](scripts/run_experiments.py) outputs in `results/`.

---

## Before vs. After Engineering Fixes

Reproducing the pre-fix baseline (`results/baseline_before/`, $N_{\text{test}}=100$) uncovered broken `no_answer_probability` extraction (always `0.0`), empty-span domination under Hugging Face's QA pipeline, missing `questions_clean.csv` generation from raw JSON, and `train-v2.0` contamination with `deepset/roberta-base-squad2`. Comparing before vs. after on held-out test evaluations:

| Metric (`Answerability Classifier`) | Before Baseline (`N=100`, pre-fix) | After Fixes (`N=300`, `dev-v2.0`) |
| :--- | :---: | :---: |
| **Source Split** | Mixed splits (`train-v2.0` leakage) | Strict `dev-v2.0` only (0 overlap with reader training) |
| **BM25 Corpus** | Split-only (`~98–300` passages) | All `1,204` `dev-v2.0` passages (`20,239` in demo app) |
| **Reader Scoring** | HF `pipeline()`, `no_answer_prob = 0.0` constant | Direct logit decoding (`null_score_diff`, sliding window) |
| **Precision** | 0.4941 | **0.7857** |
| **Recall** | 0.8400 | 0.8067 |
| **F1 Score** | 0.6222 | **0.7961** |
| **Coverage** | 0.8500 | 0.5133 |
| **False-Answer Rate (FAR)** | 0.8600 | **0.2200** (`95% CI [0.1543, 0.2847]`) |
| **Accepted Exact Match** | 0.0118 | **0.6818** |
| **Overall Exact Match** | 0.0800 | **0.7400** |
| **Overall Token F1** | 0.0800 | **0.7596** |

---

## Key Empirical Results (Held-Out Test Set)

### 1. Retrieval Diagnostics (`BM25Okapi`, `1,204` `dev-v2.0` Passages)

From `results/retrieval_recall_summary.csv`:

| Split | Questions | Answerable Queries | Recall@1 | Recall@5 |
| :--- | :---: | :---: | :---: | :---: |
| Train | 900 | 450 | 0.7911 | 0.9267 |
| Validation | 300 | 150 | 0.8333 | 0.9333 |
| Test | 300 | 150 | **0.8133** | **0.9533** (`143/150`) |

### 2. Validation Model Selection ($N = 300$, Goal: Max Coverage @ $\text{Val FAR} \le 0.15$)

From `results/validation_model_comparison.csv`:

| Candidate Model | Val AUROC | Val AUPRC | Selected $\tau$ | Val Cov | Val Prec | Val Rec | Val F1 | Val FAR | Max Val F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Null-Score Diff (1 feat)** *(selected)* | **0.9130** | **0.9155** | **0.550** | **0.4733** | 0.8451 | **0.8000** | **0.8219** | 0.1467 | 0.8415 |
| Logistic Regression (14 extended) | 0.8979 | 0.8881 | 0.615 | 0.4533 | 0.8456 | 0.7667 | 0.8042 | 0.1400 | **0.8443** |
| Logistic Regression (11 base) | 0.9009 | 0.8932 | 0.615 | 0.4500 | **0.8519** | 0.7667 | 0.8070 | **0.1333** | 0.8434 |
| Gradient Boosting (14 extended) | 0.9011 | 0.8987 | 0.665 | 0.4467 | 0.8358 | 0.7467 | 0.7887 | 0.1467 | 0.8333 |
| Gradient Boosting (11 base) | 0.8991 | 0.8970 | 0.655 | 0.4400 | 0.8333 | 0.7333 | 0.7801 | 0.1467 | 0.8364 |

- `deepset/roberta-base-squad2` was trained directly with the `[CLS]` null-vs-span objective on SQuAD 2.0, so univariate logistic calibration of `null_score_diff` achieved the highest validation AUROC (`0.9130`) and highest coverage (`0.4733`) under $\text{FAR} \le 0.15$.
- The serialized pipeline (`models/answerability_logreg.joblib`) preserves the full 14-feature input schema (`SimpleImputer` over `FEATURES` -> `ColumnTransformer` selecting `null_score_diff` -> `StandardScaler` -> `LogisticRegression`).

### 3. Held-Out Test Strategy Comparison ($N = 300$, 7 Unseen `dev-v2.0` Articles)

From `results/strategy_comparison.csv`, `results/answer_quality_by_strategy.csv`, and `results/bootstrap_confidence_intervals.csv`:

| Strategy | Prec | Rec | F1 | Acc | Cov | FAR | FAbR | AUROC | Accepted EM | Overall EM | Overall Token F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Always answer** | 0.5000 | **1.0000** | 0.6667 | 0.5000 | **1.0000** | 1.0000 | **0.0000** | 0.5000 | 0.4000 | 0.4000 | 0.4251 |
| **BM25 threshold ($\tau=9.41$)** | 0.4966 | 0.9867 | 0.6607 | 0.4933 | 0.9933 | 1.0000 | 0.0133 | 0.5719 | 0.3960 | 0.3933 | 0.4184 |
| **Answerability classifier ($\tau=0.55$)** | **0.7857** | 0.8067 | **0.7961** | **0.7933** | 0.5133 | **0.2200** | 0.1933 | **0.8829** | **0.6818** | **0.7400** | **0.7596** |

- **Raw reader quality on test answerable queries:** `EM = 0.8000`, `Token F1 = 0.8502` across all `150` answerable test questions (`EM = 0.8322`, `Token F1 = 0.8814` on the `143` where top-5 retrieval contained the gold passage).
- **Selected classifier 95% bootstrap confidence intervals ($B = 2{,}000$):** Precision `[0.7208, 0.8507]`, Recall `[0.7419, 0.8679]`, F1 `[0.7448, 0.8445]`, Coverage `[0.4566, 0.5667]`, FAR `[0.1543, 0.2847]`, FAbR `[0.1321, 0.2581]`, Overall EM `[0.6900, 0.7900]`, AUROC `[0.8426, 0.9198]`.
- **Key insights:** BM25 thresholding fails (`FAR = 1.0000`, `AUROC = 0.5719`) because SQuAD 2.0 unanswerable questions are adversarially crafted with high lexical overlap against distractor passages. Calibrating `null_score_diff` cuts FAR from `1.00` to `0.22` while lifting end-to-end Overall Exact Match from `0.4000` to `0.7400`.

### 4. Held-Out Test Model Comparison (Post-Selection Audit)

From `results/phase4_model_test_comparison.csv`:

| Model | Test AUROC | Test AUPRC | AURC (Gating) | AURC (QA Risk) | Cov | F1 | FAR | Accepted EM | Overall EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Null-Score Diff (1 feat)** *(selected)* | **0.8829** | **0.8753** | **0.2238** | **0.3108** | **0.5133** | **0.7961** | 0.2200 | 0.6818 | 0.7400 |
| Logistic Regression (11 base) | 0.8803 | 0.8620 | 0.2314 | 0.3150 | 0.4833 | 0.7864 | 0.1933 | 0.6966 | 0.7400 |
| Logistic Regression (14 extended) | 0.8825 | 0.8726 | 0.2254 | 0.3178 | 0.4833 | 0.7932 | **0.1867** | **0.7034** | **0.7467** |
| Gradient Boosting (11 base) | 0.8780 | 0.8674 | 0.2285 | 0.3208 | 0.4833 | 0.7932 | **0.1867** | **0.7034** | **0.7467** |
| Gradient Boosting (14 extended) | 0.8767 | 0.8576 | 0.2353 | 0.3232 | 0.4767 | 0.7782 | 0.1933 | 0.6993 | 0.7367 |

---

## System Architecture

```
User Question
      │
      ▼
BM25Okapi Retriever (k = 5; 1,204 dev-v2.0 passages in eval / 20,239 in app)
      │
      ▼
deepset/roberta-base-squad2 Reader (sliding window max_length=384, stride=128)
  • Real [CLS] null score & best non-null span logit score across top-k passages
  • Non-empty span preference (falls back to empty only if all candidates are empty)
      │
      ▼
14-Feature Operational Extractor (no source_passage_retrieved leakage)
      │
      ▼
Calibrated Answerability Classifier (Null-Score Diff Logistic Regression, tau = 0.55)
      ├── P(answerable) >= tau ──▶ Return Best Non-Empty Span
      └── P(answerable) <  tau ──▶ ABSTAIN (empty / withheld)
```

---

## Engineered Features (14 Inference-Available Signals)

`source_passage_retrieved` is strictly excluded from model features and kept only for offline retrieval recall diagnostics.

| Feature Name | Category | Description |
| :--- | :--- | :--- |
| `top_bm25_score` | Retrieval | Highest BM25 score among top-5 retrieved passages |
| `second_bm25_score` | Retrieval | Second-highest BM25 score among top-5 passages |
| `bm25_score_gap` | Retrieval | Margin `top_bm25_score - second_bm25_score` |
| `mean_topk_bm25` | Retrieval | Mean BM25 score across retrieved passages |
| `qa_score` | Reader | Softmax-normalized span confidence vs. null score of selected candidate |
| `qa_no_answer_probability` | Reader | Real `[CLS]` null probability derived from `(null_score, best_span_score)` |
| `null_score_diff` | Reader | Raw logit difference `null_score - best_span_score` (negative = answerable) |
| `predicted_answer_length` | Reader | Word count of the selected span |
| `answer_nonempty` | Reader | Binary indicator (`1.0` if extracted span is non-empty, else `0.0`) |
| `question_length` | Query | Whitespace word count of the question |
| `question_token_count` | Query | Unique alphanumeric token count in the question |
| `span_score_margin` | Multi-Passage | Top non-empty passage `qa_score` minus runner-up non-empty passage `qa_score` |
| `passage_answer_agreement` | Multi-Passage | Fraction of top-k passages agreeing on the normalized answer |
| `question_passage_overlap` | Query-Passage | Token overlap ratio between question and selected passage |

---

## Methodology & Experimental Rigor

- **No reader-training contamination:** Since `deepset/roberta-base-squad2` was trained on SQuAD 2.0 `train-v2.0`, all experiment splits are drawn strictly from `dev-v2.0` (`11,873` questions, `35` articles, `1,204` paragraphs).
- **Article-level partitioning (`GroupShuffleSplit`, seed `42`):** `900` Train (`21` articles) / `300` Validation (`7` articles) / `300` Test (`7` articles), balanced `50%/50%` answerable/unanswerable with `0` article overlap across splits.
- **Full-source retrieval corpus:** Evaluation indexes all `1,204` passages from `dev-v2.0` (cached QA outputs stored in `results/cache/dev_qa_pair_cache.jsonl`).
- **Validation-only threshold & model selection:** All 5 candidate models and $\tau$ values were selected strictly on validation (`N=300`) before single-pass test evaluation.

---

## Repository Structure

```
Rag_ab/
├── app.py                          # Interactive Streamlit application
├── generate_figures.py             # Generates 300-DPI figures into results/figures/
├── requirements.txt                # Pinned Python dependencies
├── models/
│   └── answerability_logreg.joblib # Validation-selected calibrated gating model
├── notebooks/                      # Step-by-step experimental notebooks (01–09)
├── scripts/
│   ├── prepare_data.py             # Builds processed CSVs from SQuAD 2.0 raw JSONs
│   └── run_experiments.py          # Single-command end-to-end experiment runner
├── src/
│   ├── __init__.py
│   ├── data/inspect_dataset.py
│   └── pipeline.py                 # BM25Retriever, QAReader, 14-feature RAGAbstentionPipeline
└── tests/                          # Unit tests (evaluation, features, pipeline)
```

---

## Installation & Setup

### Prerequisites
- Python 3.11+ (tested on Windows 11 with Python 3.11 / 3.14)
- Raw SQuAD 2.0 files (`data/raw/train-v2.0.json`, `data/raw/dev-v2.0.json`)

### Setup
```bash
git clone https://github.com/Yussefech31/rag_abstention_project.git
cd rag_abstention_project

# On Windows (PowerShell)
python -m venv rag
.\rag\Scripts\Activate.ps1

# On Linux / macOS
python -m venv rag
source rag/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Execution & Reproducibility

### 1. Run End-to-End Experiments (One Command)
From a fresh clone, this builds `data/processed/*.csv` from raw JSONs, splits `dev-v2.0` by article, runs/caches logit-based QA inference, tunes on validation, evaluates on test with bootstrap CIs, and generates all CSVs and figures:
```bash
python scripts/run_experiments.py
```

### 2. Run Automated Tests
```bash
pytest tests -v
```

### 3. Launch the Streamlit Application
```bash
streamlit run app.py
```

### 4. Regenerate Figures Standalone
```bash
python generate_figures.py
```

---

## Scientific Figures

`generate_figures.py` saves all 300-DPI figures to `results/figures/`:
- `fig2_dataset_distribution.png` — Stratified article-level split counts
- `fig3_bm25_score_distribution.png` — Answerable vs. unanswerable BM25 overlap
- `fig4_bm25_scores_per_split.png` — BM25 distributions across splits
- `fig5_threshold_selection.png` — Validation coverage / FAR / F1 trade-off curve ($\tau = 0.55$)
- `fig6_strategy_comparison.png` — Precision, Recall, F1, Coverage, FAR across strategies
- `fig7_precision_recall_curve.png` — Held-out test Precision-Recall trajectory
- `fig8_confusion_matrix.png` — Test set answerability confusion matrix
- `fig9_error_analysis.png` — Error breakdown (false answers vs. false abstentions)
- `fig10_risk_coverage.png` — Selective risk-coverage & AURC curves across candidate models

---

## Remaining Limitations

1. **Cross-article threshold shift:** Validation (`7` articles) tuned $\tau = 0.550$ for $\text{FAR} \le 0.15$ (`0.1467`), whereas held-out test (`7` unseen articles) yielded $\text{FAR} = 0.2200$ (`95% CI [0.1543, 0.2847]`). Evaluating on only `35` `dev-v2.0` articles total limits stability of validation-selected operating points.
2. **Corpus & sample scale:** Restricting strictly to `dev-v2.0` avoids overlap with `deepset/roberta-base-squad2` training data (`train-v2.0`), leaving `1,500` balanced queries (`900/300/300`) out of `11,873` dev queries and a `1,204`-passage benchmark index.
3. **Reader upper bound & SQuAD labels:** System-level answerability differs from dataset labels whenever BM25 misses the gold passage (`4.7%` of answerable test queries at `k=5`) or the reader extracts an imperfect span (`Accepted EM = 0.6818` vs. `Precision = 0.7857`).
4. **Cross-encoder reranking not included:** `sentence_transformers.CrossEncoder` failed to import under the pinned `transformers==4.57.1` / `huggingface_hub` environment (`BucketNotFoundError` import mismatch), so retrieval uses lexical BM25 only.
5. **Extractive single-span scope:** Predictions are extractive spans from Wikipedia paragraphs; multi-hop or generative abstention with LLMs is outside this pipeline's scope.
