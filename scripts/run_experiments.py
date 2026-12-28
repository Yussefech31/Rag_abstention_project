"""
scripts/run_experiments.py
End-to-End Experiment Runner for RAG Abstention Study (Phase 3 Design).

Implements:
1. SQuAD 2.0 dev-v2.0 Only Article-Level Splitting (zero overlap with train-v2.0 used to train deepset/roberta-base-squad2)
2. Full-Source BM25Okapi Indexing (all 1,204 dev-v2.0 passages) & Retrieval Recall@1 / Recall@5 Diagnostics
3. Cached Batched Logit-Based RoBERTa QA Inference (deepset/roberta-base-squad2, sliding window, real null/span scores)
4. 11 Inference-Available Predictive Features (including null_score_diff; source_passage_retrieved strictly excluded)
5. Model Training (LogisticRegression, class_weight='balanced') & Validation-Only Threshold Tuning
6. Held-Out Test Evaluation separating:
   - Retrieval Recall@1 and Recall@5
   - Dataset-level Answerability (is_answerable)
   - System-level Answerability (is_answerable & source_passage_retrieved)
   - End-to-End Answer Correctness (Exact Match & Token F1)
"""

import argparse
import os
import sys
import json
import time
import subprocess
from pathlib import Path
from collections import Counter

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from prepare_data import ensure_processed_data
from src.pipeline import (
    FEATURES as PREDICTIVE_FEATURES,
    tokenize,
    token_set,
    QAReader,
    select_best_candidate,
)

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)
import joblib
from rank_bm25 import BM25Okapi
import re

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = PROJECT_ROOT
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
MODELS_DIR = ROOT / "models"

for d in [SPLITS_DIR, RESULTS_DIR, CACHE_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
DEFAULT_TARGET_COUNTS = {
    "train": (450, 450),       # 900 dev examples (50% answerable, 50% unanswerable)
    "validation": (150, 150),  # 300 dev examples
    "test": (150, 150),        # 300 dev examples
}

ARTICLES = {"a", "an", "the"}
PUNCT = re.compile(r"[^\w\s]")


def normalize_answer(s: str) -> str:
    """Standard SQuAD answer normalization."""
    s = str(s).lower()
    s = PUNCT.sub(" ", s)
    tokens = [t for t in s.split() if t not in ARTICLES]
    return " ".join(tokens)


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p = normalize_answer(pred).split()
    g = normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2.0 * precision * recall / (precision + recall)


def best_reference_score(pred: str, answers: list, metric_fn) -> float:
    refs = [a.get("text", "") for a in answers if isinstance(a, dict) and "text" in a]
    if not refs:
        return 0.0
    return max(metric_fn(pred, ref) for ref in refs)


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Dev-v2.0 Only Article-Level Splitting
# ══════════════════════════════════════════════════════════════════════════════
def step1_split_dataset(use_all_dev: bool = False):
    print("\n" + "=" * 70)
    target_desc = "ALL dev-v2.0 (~11,873)" if use_all_dev else "1,500 dev-v2.0 (900/300/300)"
    print(f"STEP 1: Dev-v2.0 Article-Level Group Splitting ({target_desc})")
    print("=" * 70)

    clean_path = PROCESSED_DIR / "questions_clean.csv"
    if not clean_path.exists():
        ensure_processed_data(raw_dir=DATA_DIR / "raw", processed_dir=PROCESSED_DIR)
    if not clean_path.exists():
        raise FileNotFoundError(f"Missing {clean_path}")

    df = pd.read_csv(clean_path)
    df = df[df["source_split"] == "dev"].copy().reset_index(drop=True)
    df["answers"] = df["answers"].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
    df["is_answerable"] = df["is_answerable"].astype(bool)

    print(
        f"Loaded dev-v2.0 pool: {len(df):,} questions across "
        f"{df['article_title'].nunique()} articles and {df['paragraph_id'].nunique():,} passages."
    )

    # Hold out 20% of dev articles for test; 25% of remainder (=20% overall) for validation
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    dev_idx, test_idx = next(gss_test.split(df, groups=df["article_title"]))
    dev_pool = df.iloc[dev_idx].copy()
    test_pool = df.iloc[test_idx].copy()

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    train_idx, val_idx = next(gss_val.split(dev_pool, groups=dev_pool["article_title"]))
    train_pool = dev_pool.iloc[train_idx].copy()
    val_pool = dev_pool.iloc[val_idx].copy()

    pools = {"train": train_pool, "validation": val_pool, "test": test_pool}

    def balanced_sample(pool: pd.DataFrame, n_pos: int, n_neg: int, seed: int) -> pd.DataFrame:
        pos = pool[pool.is_answerable == True]
        neg = pool[pool.is_answerable == False]
        n_p = min(n_pos, len(pos))
        n_n = min(n_neg, len(neg))
        sampled = pd.concat([
            pos.sample(n=n_p, random_state=seed),
            neg.sample(n=n_n, random_state=seed + 1),
        ], ignore_index=True)
        return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    splits = {}
    for i, name in enumerate(["train", "validation", "test"]):
        if use_all_dev:
            splits[name] = pools[name].sample(frac=1.0, random_state=SEED + i).reset_index(drop=True)
        else:
            n_pos, n_neg = DEFAULT_TARGET_COUNTS[name]
            splits[name] = balanced_sample(pools[name], n_pos, n_neg, SEED + i)
        print(
            f"  {name:10s} -> Total: {len(splits[name]):4d} "
            f"(Ans: {(splits[name].is_answerable == True).sum():4d}, "
            f"Unans: {(splits[name].is_answerable == False).sum():4d}) | "
            f"Articles: {splits[name].article_title.nunique():2d}"
        )

    # Verify strict zero article leakage
    train_arts = set(splits["train"].article_title)
    val_arts = set(splits["validation"].article_title)
    test_arts = set(splits["test"].article_title)

    assert len(train_arts & val_arts) == 0, "Leakage between train and validation!"
    assert len(train_arts & test_arts) == 0, "Leakage between train and test!"
    assert len(val_arts & test_arts) == 0, "Leakage between validation and test!"

    total_samples = sum(len(s) for s in splits.values())
    metadata = {
        "seed": SEED,
        "source_split": "dev-v2.0",
        "total_examples": total_samples,
        "policy": "GroupShuffleSplit by article_title on dev-v2.0 only (avoiding roberta-base-squad2 train-v2.0 contamination)",
        "splits": {
            k: {
                "total": len(v),
                "answerable": int((v.is_answerable == True).sum()),
                "unanswerable": int((v.is_answerable == False).sum()),
                "unique_articles": int(v.article_title.nunique()),
            }
            for k, v in splits.items()
        },
    }
    with (SPLITS_DIR / "split_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for name, part in splits.items():
        export = part.copy()
        export["answers"] = export["answers"].apply(lambda x: json.dumps(x, ensure_ascii=False))
        export.to_csv(SPLITS_DIR / f"{name}.csv", index=False, encoding="utf-8")
        with (SPLITS_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in part.to_dict(orient="records"):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Full dev-v2.0 passage corpus (all 1,204 paragraphs of dev-v2.0)
    dev_corpus = (
        df[["paragraph_id", "article_title", "context"]]
        .drop_duplicates("paragraph_id")
        .reset_index(drop=True)
    )
    dev_corpus.to_csv(SPLITS_DIR / "dev_corpus.csv", index=False, encoding="utf-8")

    print(f"✓ Split complete. Verified disjoint dev-v2.0 articles. Saved to {SPLITS_DIR}.")
    return splits, dev_corpus


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: Full-Corpus BM25 Retrieval & Recall@1 / Recall@5 Diagnostics
# ══════════════════════════════════════════════════════════════════════════════
def step2_bm25_retrieval(splits, dev_corpus: pd.DataFrame, top_k: int = 5):
    print("\n" + "=" * 70)
    print(f"STEP 2: Full dev-v2.0 BM25 Indexing ({len(dev_corpus):,} passages) & Retrieval (k={top_k})")
    print("=" * 70)

    corpus = dev_corpus.copy().reset_index(drop=True)
    corpus["tokens"] = corpus["context"].map(tokenize)
    bm25 = BM25Okapi(corpus["tokens"].tolist())

    retrieval_results = {}
    recall_rows = []

    for name, df in splits.items():
        rows = []
        for row in df.itertuples(index=False):
            q_tokens = tokenize(row.question)
            if q_tokens:
                scores = bm25.get_scores(q_tokens)
                order = np.argsort(scores)[::-1][:top_k]
                hits = corpus.iloc[order].copy()
                scores_k = scores[order]
            else:
                hits = corpus.head(top_k).copy()
                scores_k = np.zeros(len(hits))

            top_score = float(scores_k[0]) if len(scores_k) > 0 else 0.0
            second_score = float(scores_k[1]) if len(scores_k) > 1 else 0.0
            gap = top_score - second_score
            mean_score = float(scores_k.mean()) if len(scores_k) > 0 else 0.0
            retrieved_ids = list(hits["paragraph_id"])
            source_rank1 = int(len(retrieved_ids) > 0 and row.paragraph_id == retrieved_ids[0])
            source_retrieved = int(row.paragraph_id in set(retrieved_ids))

            rows.append({
                "question_id": row.question_id,
                "top_bm25_score": top_score,
                "second_bm25_score": second_score,
                "bm25_score_gap": gap,
                "mean_topk_bm25": mean_score,
                "source_passage_rank1": source_rank1,          # Offline diagnostic only
                "source_passage_retrieved": source_retrieved,  # Offline diagnostic only
                "retrieved_passage_ids": json.dumps(retrieved_ids),
            })

        ret_df = pd.DataFrame(rows)
        ret_df.to_csv(RESULTS_DIR / f"{name}_retrieval_features.csv", index=False)
        retrieval_results[name] = ret_df

        merged_diag = df[["question_id", "is_answerable"]].merge(ret_df, on="question_id")
        ans_sub = merged_diag[merged_diag["is_answerable"]]
        r1 = float(ans_sub["source_passage_rank1"].mean()) if len(ans_sub) else 0.0
        r5 = float(ans_sub["source_passage_retrieved"].mean()) if len(ans_sub) else 0.0
        recall_rows.append({
            "split": name,
            "total_questions": len(df),
            "answerable_questions": len(ans_sub),
            "corpus_passages": len(corpus),
            "recall_at_1": r1,
            "recall_at_5": r5,
        })
        print(
            f"✓ {name:10s}: saved {len(ret_df)} rows | Answerable Recall@1={r1:.4f} | Recall@5={r5:.4f}"
        )

    recall_df = pd.DataFrame(recall_rows)
    recall_df.to_csv(RESULTS_DIR / "retrieval_recall_summary.csv", index=False)
    return retrieval_results


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Cached Logit-Based RoBERTa QA Inference
# ══════════════════════════════════════════════════════════════════════════════
def _load_qa_cache(cache_path: Path) -> dict:
    cache = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cache[(rec["question_id"], rec["paragraph_id"])] = rec
    return cache


def step3_qa_inference(splits, dev_corpus: pd.DataFrame, top_k: int = 5):
    print("\n" + "=" * 70)
    print("STEP 3: Cached Logit-Based RoBERTa QA Inference (deepset/roberta-base-squad2)")
    print("=" * 70)

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    cache_path = CACHE_DIR / "dev_qa_pair_cache.jsonl"
    qa_cache = _load_qa_cache(cache_path)
    print(f"Loaded {len(qa_cache):,} cached (question, passage) QA entries from {cache_path}.")

    corpus_idx = dev_corpus.set_index("paragraph_id")
    reader = QAReader(batch_size=8)

    qa_results = {}
    for name, df in splits.items():
        print(f"Processing QA inference on {name} split ({len(df)} questions)...")
        ret_df = pd.read_csv(RESULTS_DIR / f"{name}_retrieval_features.csv").set_index("question_id")

        # Determine which (question_id, pid) pairs are missing from cache
        missing_pairs = []
        missing_keys = []
        seen_keys = set(qa_cache.keys())
        for row in df.itertuples(index=False):
            pids = json.loads(ret_df.loc[row.question_id, "retrieved_passage_ids"])[:top_k]
            for pid in pids:
                key = (row.question_id, pid)
                if pid in corpus_idx.index and key not in seen_keys:
                    seen_keys.add(key)
                    missing_keys.append(key)
                    missing_pairs.append((row.question, corpus_idx.loc[pid, "context"]))

        if missing_pairs:
            print(f"  [{name}] Running batched logit inference for {len(missing_pairs):,} uncached pairs...")
            t0 = time.time()
            chunk_size = 125  # 25 questions x 5 passages per flush
            with cache_path.open("a", encoding="utf-8") as cf:
                for start in range(0, len(missing_pairs), chunk_size):
                    end = min(start + chunk_size, len(missing_pairs))
                    preds = reader.extract_batch(missing_pairs[start:end])
                    for (qid, pid), pred in zip(missing_keys[start:end], preds):
                        rec = {
                            "question_id": qid,
                            "paragraph_id": pid,
                            "answer": pred["answer"],
                            "qa_score": float(pred["qa_score"]),
                            "best_span_score": float(pred["best_span_score"]),
                            "null_score": float(pred["null_score"]),
                            "null_score_diff": float(pred["null_score_diff"]),
                            "qa_no_answer_probability": float(pred["qa_no_answer_probability"]),
                        }
                        qa_cache[(qid, pid)] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                    print(
                        f"  [{name}] {end}/{len(missing_pairs)} pairs cached ({time.time() - t0:.1f}s)"
                    )
        else:
            print(f"  [{name}] All pairs hit cache! 0 model forward passes needed.")

        # Assemble best prediction & save per-question candidate lists
        outputs = []
        cand_path = RESULTS_DIR / f"{name}_qa_candidates.jsonl"
        with cand_path.open("w", encoding="utf-8") as cand_f:
            for row in df.itertuples(index=False):
                pids = json.loads(ret_df.loc[row.question_id, "retrieved_passage_ids"])[:top_k]
                candidates = []
                for rank_i, pid in enumerate(pids, start=1):
                    key = (row.question_id, pid)
                    if key in qa_cache:
                        c = dict(qa_cache[key])
                        c["passage_id"] = pid
                        c["rank"] = rank_i
                        candidates.append(c)

                best = select_best_candidate(candidates)
                outputs.append({
                    "question_id": row.question_id,
                    "predicted_answer": best["answer"],
                    "qa_score": float(best["qa_score"]),
                    "qa_no_answer_probability": float(best["qa_no_answer_probability"]),
                    "best_span_score": float(best.get("best_span_score", 0.0)),
                    "null_score": float(best.get("null_score", 0.0)),
                    "null_score_diff": float(best.get("null_score_diff", 0.0)),
                    "selected_passage_id": best.get("passage_id"),
                })
                cand_f.write(
                    json.dumps(
                        {"question_id": row.question_id, "candidates": candidates},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        qa_df = pd.DataFrame(outputs)
        qa_df.to_csv(RESULTS_DIR / f"{name}_qa_predictions.csv", index=False)
        qa_results[name] = qa_df
        print(f"✓ Saved {name}_qa_predictions.csv and {name}_qa_candidates.jsonl ({len(qa_df)} rows).")

    return qa_results


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: Feature Assembly & Classifier Training (11 Features)
# ══════════════════════════════════════════════════════════════════════════════
def step4_feature_assembly_and_training(splits):
    print("\n" + "=" * 70)
    print(f"STEP 4: Assemble {len(PREDICTIVE_FEATURES)} Features and Train Classifier")
    print("=" * 70)

    data = {}
    for name in ["train", "validation", "test"]:
        q_df = splits[name].copy()
        r_df = pd.read_csv(RESULTS_DIR / f"{name}_retrieval_features.csv")
        a_df = pd.read_csv(RESULTS_DIR / f"{name}_qa_predictions.csv")

        overlap_r = [c for c in r_df.columns if c in q_df.columns and c != "question_id"]
        overlap_a = [c for c in a_df.columns if c in q_df.columns and c != "question_id"]
        r_df = r_df.drop(columns=overlap_r)
        a_df = a_df.drop(columns=overlap_a)

        merged = q_df.merge(r_df, on="question_id").merge(a_df, on="question_id")

        # Compute query & answer length features
        merged["question_length"] = merged["question"].fillna("").str.split().str.len().astype(float)
        merged["predicted_answer_length"] = merged["predicted_answer"].fillna("").str.split().str.len().astype(float)
        merged["question_token_count"] = merged["question"].map(lambda q: float(len(token_set(q))))
        merged["answer_nonempty"] = (merged["predicted_answer"].fillna("").str.strip() != "").astype(float)
        # Clarified system-level answerability: gold answerable AND gold passage retrieved in top-k
        merged["system_answerable"] = merged["is_answerable"].astype(bool) & (
            merged["source_passage_retrieved"].astype(int) == 1
        )

        data[name] = merged

    X_train = data["train"][PREDICTIVE_FEATURES]
    y_train = data["train"]["is_answerable"].astype(int)

    print("Training Logistic Regression pipeline on", len(X_train), "dev-v2.0 examples...")
    print(f"Predictive features ({len(PREDICTIVE_FEATURES)}):", PREDICTIVE_FEATURES)

    classifier_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])
    classifier_pipeline.fit(X_train, y_train)

    joblib.dump(classifier_pipeline, MODELS_DIR / "answerability_logreg.joblib")
    print(f"✓ Model trained and saved to {MODELS_DIR / 'answerability_logreg.joblib'}.")

    # Validation: Tune Decision Threshold on validation ONLY
    X_val = data["validation"][PREDICTIVE_FEATURES]
    y_val = data["validation"]["is_answerable"].astype(int)
    val_probs = classifier_pipeline.predict_proba(X_val)[:, 1]

    threshold_grid = np.linspace(0.05, 0.95, 91)
    t_rows = []
    for t in threshold_grid:
        pred = (val_probs >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)
        acc = accuracy_score(y_val, pred)
        t_rows.append({"threshold": float(t), "precision": p, "recall": r, "f1": f1, "accuracy": acc})

    val_thresholds_df = pd.DataFrame(t_rows)
    best_row = val_thresholds_df.loc[val_thresholds_df["f1"].idxmax()]
    best_classifier_thresh = float(best_row["threshold"])
    val_thresholds_df.to_csv(RESULTS_DIR / "classifier_validation_thresholds.csv", index=False)
    print(f"✓ Best Validation Classifier Threshold: tau = {best_classifier_thresh:.2f} (F1: {best_row['f1']:.4f})")

    # Tune BM25 threshold on validation ONLY
    bm25_val_scores = data["validation"]["top_bm25_score"].to_numpy()
    bm25_cands = np.unique(np.quantile(bm25_val_scores, np.linspace(0.0, 1.0, 101)))
    b_rows = []
    for bt in bm25_cands:
        b_pred = (bm25_val_scores >= bt).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_val, b_pred, average="binary", zero_division=0)
        b_rows.append({"threshold": float(bt), "precision": p, "recall": r, "f1": f1})
    bm25_th_df = pd.DataFrame(b_rows).sort_values("f1", ascending=False)
    best_bm25_thresh = float(bm25_th_df.iloc[0]["threshold"])
    print(f"✓ Best Validation BM25 Threshold: tau = {best_bm25_thresh:.2f}")

    # Save validation decisions
    pd.DataFrame({
        "question_id": data["validation"]["question_id"],
        "always_answer": True,
        "bm25_threshold_answer": (data["validation"]["top_bm25_score"] >= best_bm25_thresh),
    }).to_csv(RESULTS_DIR / "validation_threshold_decisions.csv", index=False)

    return data, classifier_pipeline, best_classifier_thresh, best_bm25_thresh


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Held-Out Test Evaluation (Answerability, System Answerability, Correctness)
# ══════════════════════════════════════════════════════════════════════════════
def _compute_binary_gating_metrics(y_true_bool: np.ndarray, dec: np.ndarray) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true_bool, dec, average="binary", zero_division=0)
    acc = accuracy_score(y_true_bool, dec)
    cov = float(dec.mean())
    unans = ~y_true_bool
    ans = y_true_bool
    far = float(dec[unans].mean()) if unans.any() else 0.0
    fabr = float((~dec[ans]).mean()) if ans.any() else 0.0
    tn, fp, fn, tp = confusion_matrix(y_true_bool, dec, labels=[False, True]).ravel()
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "accuracy": float(acc),
        "coverage": cov,
        "false_answer_rate": far,
        "false_abstention_rate": fabr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def step5_evaluate_test(data, classifier, clf_threshold, bm25_threshold):
    print("\n" + "=" * 70)
    print("STEP 5: Held-Out Test Set Evaluation")
    print("=" * 70)

    test = data["test"].copy()
    X_test = test[PREDICTIVE_FEATURES]
    y_test_bool = test["is_answerable"].astype(bool).to_numpy()
    y_sys_bool = test["system_answerable"].astype(bool).to_numpy()

    test_probs = classifier.predict_proba(X_test)[:, 1]
    has_nonempty = (test["predicted_answer"].fillna("").str.strip() != "").to_numpy()

    clf_decisions = (test_probs >= clf_threshold) & has_nonempty
    bm25_decisions = (test["top_bm25_score"].to_numpy() >= bm25_threshold) & has_nonempty
    always_decisions = has_nonempty

    pd.DataFrame({
        "question_id": test["question_id"],
        "classifier_prob": test_probs,
        "classifier_answer": clf_decisions,
    }).to_csv(RESULTS_DIR / "test_classifier_predictions.csv", index=False)

    pd.DataFrame({
        "question_id": test["question_id"],
        "always_answer": always_decisions,
        "bm25_threshold_answer": bm25_decisions,
    }).to_csv(RESULTS_DIR / "test_threshold_decisions.csv", index=False)

    strategies = {
        "Always answer": always_decisions,
        "BM25 threshold": bm25_decisions,
        "Answerability classifier": clf_decisions,
    }

    # Precompute Exact Match & Token F1 against gold references
    test["exact_match"] = test.apply(
        lambda r: best_reference_score(r["predicted_answer"], r["answers"], exact_match) if r["is_answerable"] else 0.0,
        axis=1,
    )
    test["token_f1"] = test.apply(
        lambda r: best_reference_score(r["predicted_answer"], r["answers"], token_f1) if r["is_answerable"] else 0.0,
        axis=1,
    )

    ans_mask = y_test_bool
    sys_ans_mask = y_sys_bool
    r_at_1 = float(test.loc[ans_mask, "source_passage_rank1"].mean()) if ans_mask.any() else 0.0
    r_at_5 = float(test.loc[ans_mask, "source_passage_retrieved"].mean()) if ans_mask.any() else 0.0
    raw_ans_em = float(test.loc[ans_mask, "exact_match"].mean()) if ans_mask.any() else 0.0
    raw_ans_f1 = float(test.loc[ans_mask, "token_f1"].mean()) if ans_mask.any() else 0.0
    raw_sys_em = float(test.loc[sys_ans_mask, "exact_match"].mean()) if sys_ans_mask.any() else 0.0
    raw_sys_f1 = float(test.loc[sys_ans_mask, "token_f1"].mean()) if sys_ans_mask.any() else 0.0

    comparison_rows = []
    sys_comparison_rows = []
    quality_rows = []

    for strat_name, dec in strategies.items():
        ds_metrics = _compute_binary_gating_metrics(y_test_bool, dec)
        sys_metrics = _compute_binary_gating_metrics(y_sys_bool, dec)

        overall_em_list = []
        overall_f1_list = []
        for is_ans, accepted, em_val, f1_val in zip(y_test_bool, dec, test["exact_match"], test["token_f1"]):
            if not is_ans:
                overall_em_list.append(1.0 if not accepted else 0.0)
                overall_f1_list.append(1.0 if not accepted else 0.0)
            else:
                overall_em_list.append(em_val if accepted else 0.0)
                overall_f1_list.append(f1_val if accepted else 0.0)

        overall_em = float(np.mean(overall_em_list))
        overall_token_f1 = float(np.mean(overall_f1_list))

        if dec.sum() > 0:
            accepted_em = float(test.loc[dec & ans_mask, "exact_match"].sum() / dec.sum())
            accepted_token_f1 = float(test.loc[dec & ans_mask, "token_f1"].sum() / dec.sum())
        else:
            accepted_em = 0.0
            accepted_token_f1 = 0.0

        comparison_rows.append({
            "strategy": strat_name,
            **ds_metrics,
            "exact_match": overall_em,
            "token_f1": overall_token_f1,
        })

        sys_comparison_rows.append({
            "strategy": strat_name,
            **sys_metrics,
            "exact_match": overall_em,
            "token_f1": overall_token_f1,
        })

        quality_rows.append({
            "strategy": strat_name,
            "coverage": ds_metrics["coverage"],
            "accepted_exact_match": accepted_em,
            "accepted_token_f1": accepted_token_f1,
            "overall_exact_match": overall_em,
            "overall_token_f1": overall_token_f1,
            "raw_answerable_em": raw_ans_em,
            "raw_answerable_token_f1": raw_ans_f1,
            "raw_retrieved_answerable_em": raw_sys_em,
            "raw_retrieved_answerable_token_f1": raw_sys_f1,
        })

    comp_df = pd.DataFrame(comparison_rows)
    sys_comp_df = pd.DataFrame(sys_comparison_rows)
    qual_df = pd.DataFrame(quality_rows)

    comp_df.to_csv(RESULTS_DIR / "strategy_comparison.csv", index=False)
    sys_comp_df.to_csv(RESULTS_DIR / "system_answerability_comparison.csv", index=False)
    qual_df.to_csv(RESULTS_DIR / "answer_quality_by_strategy.csv", index=False)

    print(f"\nTEST RETRIEVAL (N={len(test)}, answerable={ans_mask.sum()}, system_answerable={sys_ans_mask.sum()}):")
    print(f"  Recall@1 = {r_at_1:.4f} | Recall@5 = {r_at_5:.4f}")
    print(f"  Raw Reader on Answerable: EM = {raw_ans_em:.4f} | Token F1 = {raw_ans_f1:.4f}")
    print(f"  Raw Reader when Gold Retrieved (@5): EM = {raw_sys_em:.4f} | Token F1 = {raw_sys_f1:.4f}")

    print("\n" + "=" * 70)
    print(f"DATASET-LEVEL ANSWERABILITY & END-TO-END CORRECTNESS (Test N = {len(test)}):")
    print("=" * 70)
    print(comp_df[["strategy", "precision", "recall", "f1", "accuracy", "coverage", "false_answer_rate", "false_abstention_rate", "exact_match", "token_f1"]].to_string(index=False))

    print("\n" + "=" * 70)
    print(f"SYSTEM-LEVEL ANSWERABILITY (is_answerable & gold_retrieved_in_top5, Pos={sys_ans_mask.sum()}):")
    print("=" * 70)
    print(sys_comp_df[["strategy", "precision", "recall", "f1", "accuracy", "coverage", "false_answer_rate", "false_abstention_rate"]].to_string(index=False))
    print("=" * 70)

    test["classifier_answer"] = clf_decisions
    test["bm25_threshold_answer"] = bm25_decisions
    test["classifier_prob"] = test_probs

    def assign_outcome(row):
        if row.is_answerable and row.classifier_answer:
            return "Correct answer decision"
        if (not row.is_answerable) and (not row.classifier_answer):
            return "Correct abstention"
        if (not row.is_answerable) and row.classifier_answer:
            return "False answer"
        return "Unnecessary refusal"

    test["classifier_outcome"] = test.apply(assign_outcome, axis=1)
    test.to_csv(RESULTS_DIR / "test_evaluation_rows.csv", index=False)
    test.to_csv(RESULTS_DIR / "manual_error_review.csv", index=False)
    print("✓ Saved all Phase 3 evaluation CSVs.")

    return comp_df, qual_df


# ══════════════════════════════════════════════════════════════════════════════
# Main Execution
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Abstention end-to-end experiment.")
    parser.add_argument(
        "--all-dev",
        action="store_true",
        help="Use all 11,873 dev-v2.0 questions instead of the 1,500-example balanced subset.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip running generate_figures.py at the end.",
    )
    args = parser.parse_args()

    t_start = time.time()
    ensure_processed_data(raw_dir=DATA_DIR / "raw", processed_dir=PROCESSED_DIR)
    splits, dev_corpus = step1_split_dataset(use_all_dev=args.all_dev)
    step2_bm25_retrieval(splits, dev_corpus, top_k=5)
    step3_qa_inference(splits, dev_corpus, top_k=5)
    data, clf, clf_th, bm25_th = step4_feature_assembly_and_training(splits)
    step5_evaluate_test(data, clf, clf_th, bm25_th)
    if not args.skip_figures:
        print("\nGenerating figures...")
        subprocess.run([sys.executable, str(ROOT / "generate_figures.py")], check=True)
    print(f"\nAll experimental steps completed successfully in {time.time() - t_start:.1f}s.")
