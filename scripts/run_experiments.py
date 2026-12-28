"""
scripts/run_experiments.py
End-to-End Experiment Runner for RAG Abstention Study (Phases 1-4).

Implements:
1. SQuAD 2.0 dev-v2.0 Only Article-Level Splitting (zero overlap with train-v2.0 used to train deepset/roberta-base-squad2)
2. Full-Source BM25Okapi Indexing (all 1,204 dev-v2.0 passages) & Retrieval Recall@1 / Recall@5 Diagnostics
3. Cached Batched Logit-Based RoBERTa QA Inference (deepset/roberta-base-squad2, sliding window, real null/span scores)
4. 14 Inference-Available Features (11 base + span_score_margin, passage_answer_agreement, question_passage_overlap;
   source_passage_retrieved strictly excluded from X)
5. Validation-Only Model Comparison (null_score_diff alone vs LogisticRegression vs GradientBoosting, 11 vs 14 feats)
   & Threshold Selection for an explicit low-FAR goal (max coverage with validation FAR <= 0.15)
6. Held-Out Test Evaluation separating Retrieval, Dataset/System Answerability, End-to-End EM/F1,
   AUROC/AUPRC, Risk-Coverage Curves (AURC), and 2,000-resample Bootstrap 95% Confidence Intervals.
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
    BASE_FEATURES,
    FEATURES as PREDICTIVE_FEATURES,
    tokenize,
    token_set,
    normalize_answer,
    compute_candidate_aggregate_features,
    QAReader,
    select_best_candidate,
)

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
import joblib
from rank_bm25 import BM25Okapi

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
TARGET_FAR = 0.15
N_BOOTSTRAP = 2000

DEFAULT_TARGET_COUNTS = {
    "train": (450, 450),       # 900 dev examples (50% answerable, 50% unanswerable)
    "validation": (150, 150),  # 300 dev examples
    "test": (150, 150),        # 300 dev examples
}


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
            chunk_size = 125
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
                    print(f"  [{name}] {end}/{len(missing_pairs)} pairs cached ({time.time() - t0:.1f}s)")
        else:
            print(f"  [{name}] All pairs hit cache! 0 model forward passes needed.")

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
# Step 4: 14-Feature Assembly, Validation Model Comparison & FAR-Constrained Tuning
# ══════════════════════════════════════════════════════════════════════════════
def _build_model_candidates() -> dict:
    """Construct candidate classifier pipelines all accepting DataFrames with PREDICTIVE_FEATURES."""
    idx_map = {feat: i for i, feat in enumerate(PREDICTIVE_FEATURES)}
    null_idx = [idx_map["null_score_diff"]]
    base_idx = [idx_map[f] for f in BASE_FEATURES]
    ext_idx = list(range(len(PREDICTIVE_FEATURES)))

    return {
        "Null-Score Diff (1 feat)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", ColumnTransformer([("keep", "passthrough", null_idx)])),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ]),
        "Logistic Regression (11 base)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", ColumnTransformer([("keep", "passthrough", base_idx)])),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ]),
        "Logistic Regression (14 extended)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", ColumnTransformer([("keep", "passthrough", ext_idx)])),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ]),
        "Gradient Boosting (11 base)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", ColumnTransformer([("keep", "passthrough", base_idx)])),
            ("model", GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=SEED)),
        ]),
        "Gradient Boosting (14 extended)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", ColumnTransformer([("keep", "passthrough", ext_idx)])),
            ("model", GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=SEED)),
        ]),
    }


def _sweep_thresholds(y_true: np.ndarray, probs: np.ndarray, target_far: float = TARGET_FAR) -> tuple[pd.DataFrame, dict, dict]:
    """Sweep probability thresholds strictly on validation probabilities."""
    grid = np.linspace(0.05, 0.95, 181)
    rows = []
    for t in grid:
        pred = probs >= t
        p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        acc = accuracy_score(y_true, pred)
        cov = float(pred.mean())
        far = float(pred[y_true == 0].mean()) if (y_true == 0).any() else 0.0
        fabr = float((~pred[y_true == 1]).mean()) if (y_true == 1).any() else 0.0
        rows.append({
            "threshold": float(t),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "accuracy": float(acc),
            "coverage": cov,
            "false_answer_rate": far,
            "false_abstention_rate": fabr,
        })
    sweep_df = pd.DataFrame(rows)
    max_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()].to_dict()

    feasible = sweep_df[sweep_df["false_answer_rate"] <= target_far]
    if len(feasible) > 0:
        best_far_row = (
            feasible.sort_values(
                by=["coverage", "f1", "precision", "threshold"],
                ascending=[False, False, False, True],
            )
            .iloc[0]
            .to_dict()
        )
    else:
        best_far_row = sweep_df.sort_values(by=["false_answer_rate", "coverage"], ascending=[True, False]).iloc[0].to_dict()

    return sweep_df, best_far_row, max_f1_row


def step4_feature_assembly_and_training(splits, dev_corpus: pd.DataFrame):
    print("\n" + "=" * 70)
    print(f"STEP 4: Assemble {len(PREDICTIVE_FEATURES)} Features & Validation Model Selection (Goal: Max Coverage @ FAR <= {TARGET_FAR:.2f})")
    print("=" * 70)

    corpus_idx = dev_corpus.set_index("paragraph_id")
    data = {}
    for name in ["train", "validation", "test"]:
        q_df = splits[name].copy()
        r_df = pd.read_csv(RESULTS_DIR / f"{name}_retrieval_features.csv")
        a_df = pd.read_csv(RESULTS_DIR / f"{name}_qa_predictions.csv")

        overlap_r = [c for c in r_df.columns if c in q_df.columns and c != "question_id"]
        overlap_a = [c for c in a_df.columns if c in q_df.columns and c != "question_id"]
        merged = q_df.merge(r_df.drop(columns=overlap_r), on="question_id").merge(a_df.drop(columns=overlap_a), on="question_id")

        merged["question_length"] = merged["question"].fillna("").str.split().str.len().astype(float)
        merged["predicted_answer_length"] = merged["predicted_answer"].fillna("").str.split().str.len().astype(float)
        merged["question_token_count"] = merged["question"].map(lambda q: float(len(token_set(q))))
        merged["answer_nonempty"] = (merged["predicted_answer"].fillna("").str.strip() != "").astype(float)
        merged["system_answerable"] = merged["is_answerable"].astype(bool) & (
            merged["source_passage_retrieved"].astype(int) == 1
        )

        # Load candidate lists to compute shared extended inference features
        cands_map = {}
        with (RESULTS_DIR / f"{name}_qa_candidates.jsonl").open("r", encoding="utf-8") as cf:
            for line in cf:
                rec = json.loads(line)
                cands_map[rec["question_id"]] = rec["candidates"]

        margins, agreements, overlaps = [], [], []
        for row in merged.itertuples(index=False):
            cands = cands_map.get(row.question_id, [])
            pid = row.selected_passage_id
            ctx = corpus_idx.loc[pid, "context"] if pd.notna(pid) and pid in corpus_idx.index else ""
            agg = compute_candidate_aggregate_features(
                question=row.question,
                best_answer=row.predicted_answer,
                candidate_preds=cands,
                selected_context=ctx,
            )
            margins.append(agg["span_score_margin"])
            agreements.append(agg["passage_answer_agreement"])
            overlaps.append(agg["question_passage_overlap"])

        merged["span_score_margin"] = margins
        merged["passage_answer_agreement"] = agreements
        merged["question_passage_overlap"] = overlaps
        data[name] = merged

    X_train = data["train"][PREDICTIVE_FEATURES]
    y_train = data["train"]["is_answerable"].astype(int).to_numpy()
    X_val = data["validation"][PREDICTIVE_FEATURES]
    y_val = data["validation"]["is_answerable"].astype(int).to_numpy()

    candidates = _build_model_candidates()
    trained_models = {}
    val_summary_rows = []
    val_sweeps = {}
    selected_thresholds = {}

    for model_name, clf in candidates.items():
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_auroc = float(roc_auc_score(y_val, val_probs))
        val_auprc = float(average_precision_score(y_val, val_probs))
        sweep_df, far_op, f1_op = _sweep_thresholds(y_val, val_probs, target_far=TARGET_FAR)

        trained_models[model_name] = clf
        val_sweeps[model_name] = sweep_df
        selected_thresholds[model_name] = float(far_op["threshold"])

        val_summary_rows.append({
            "model": model_name,
            "val_auroc": val_auroc,
            "val_auprc": val_auprc,
            "selected_tau_far_goal": float(far_op["threshold"]),
            "val_cov_at_far_goal": float(far_op["coverage"]),
            "val_prec_at_far_goal": float(far_op["precision"]),
            "val_rec_at_far_goal": float(far_op["recall"]),
            "val_f1_at_far_goal": float(far_op["f1"]),
            "val_far_at_far_goal": float(far_op["false_answer_rate"]),
            "val_fabr_at_far_goal": float(far_op["false_abstention_rate"]),
            "max_f1_tau": float(f1_op["threshold"]),
            "max_f1": float(f1_op["f1"]),
            "max_f1_far": float(f1_op["false_answer_rate"]),
            "max_f1_cov": float(f1_op["coverage"]),
        })

    val_comp_df = pd.DataFrame(val_summary_rows).sort_values(
        by=["val_cov_at_far_goal", "val_auroc", "val_auprc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    val_comp_df.to_csv(RESULTS_DIR / "validation_model_comparison.csv", index=False)

    print("\nVALIDATION MODEL COMPARISON (N=300, strictly unseen during training):")
    print(
        val_comp_df[
            ["model", "val_auroc", "val_auprc", "selected_tau_far_goal", "val_cov_at_far_goal", "val_prec_at_far_goal", "val_f1_at_far_goal", "val_far_at_far_goal", "max_f1"]
        ].to_string(index=False)
    )

    best_model_name = str(val_comp_df.iloc[0]["model"])
    best_model = trained_models[best_model_name]
    best_classifier_thresh = float(val_comp_df.iloc[0]["selected_tau_far_goal"])
    val_sweeps[best_model_name].to_csv(RESULTS_DIR / "classifier_validation_thresholds.csv", index=False)

    joblib.dump(best_model, MODELS_DIR / "answerability_logreg.joblib")
    print(
        f"\n✓ Selected validation winner: '{best_model_name}' | "
        f"tau = {best_classifier_thresh:.3f} (Val Cov={val_comp_df.iloc[0]['val_cov_at_far_goal']:.3f}, "
        f"Val FAR={val_comp_df.iloc[0]['val_far_at_far_goal']:.3f}, Val AUROC={val_comp_df.iloc[0]['val_auroc']:.4f})"
    )
    print(f"✓ Saved model artifact to {MODELS_DIR / 'answerability_logreg.joblib'}.")

    # Tune BM25 threshold on validation (compare Max F1 and FAR<=0.15; keep validation Max-F1 as standard heuristic)
    bm25_val_scores = data["validation"]["top_bm25_score"].to_numpy()
    bm25_cands = np.unique(np.quantile(bm25_val_scores, np.linspace(0.0, 1.0, 101)))
    b_rows = []
    for bt in bm25_cands:
        b_pred = bm25_val_scores >= bt
        p, r, f1, _ = precision_recall_fscore_support(y_val, b_pred, average="binary", zero_division=0)
        cov = float(b_pred.mean())
        far = float(b_pred[y_val == 0].mean())
        b_rows.append({"threshold": float(bt), "precision": float(p), "recall": float(r), "f1": float(f1), "coverage": cov, "far": far})
    bm25_th_df = pd.DataFrame(b_rows)
    best_bm25_thresh = float(bm25_th_df.sort_values("f1", ascending=False).iloc[0]["threshold"])
    print(f"✓ Best Validation BM25 Threshold (Max F1): tau_bm25 = {best_bm25_thresh:.2f}")

    # Also save operating point summary
    op_meta = {
        "target_far": TARGET_FAR,
        "goal": f"Maximize coverage on validation subject to False-Answer Rate <= {TARGET_FAR:.2f}",
        "selected_model": best_model_name,
        "classifier_threshold": round(best_classifier_thresh, 4),
        "bm25_threshold": round(best_bm25_thresh, 4),
        "validation_auroc": float(val_comp_df.iloc[0]["val_auroc"]),
        "validation_auprc": float(val_comp_df.iloc[0]["val_auprc"]),
        "validation_coverage": float(val_comp_df.iloc[0]["val_cov_at_far_goal"]),
        "validation_f1": float(val_comp_df.iloc[0]["val_f1_at_far_goal"]),
        "validation_far": float(val_comp_df.iloc[0]["val_far_at_far_goal"]),
        "predictive_features_count": len(PREDICTIVE_FEATURES),
        "predictive_features": PREDICTIVE_FEATURES,
    }
    with (RESULTS_DIR / "selected_operating_point.json").open("w", encoding="utf-8") as f:
        json.dump(op_meta, f, indent=2)

    pd.DataFrame({
        "question_id": data["validation"]["question_id"],
        "always_answer": True,
        "bm25_threshold_answer": (data["validation"]["top_bm25_score"] >= best_bm25_thresh),
    }).to_csv(RESULTS_DIR / "validation_threshold_decisions.csv", index=False)

    return data, trained_models, selected_thresholds, best_model_name, best_classifier_thresh, best_bm25_thresh


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Held-Out Test Evaluation, Risk-Coverage Curves & Bootstrap 95% CIs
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


def _end_to_end_correctness(y_true_bool: np.ndarray, dec: np.ndarray, em_arr: np.ndarray, f1_arr: np.ndarray) -> tuple[float, float, float, float]:
    overall_em = np.where(y_true_bool, np.where(dec, em_arr, 0.0), np.where(~dec, 1.0, 0.0))
    overall_f1 = np.where(y_true_bool, np.where(dec, f1_arr, 0.0), np.where(~dec, 1.0, 0.0))
    n_acc = int(dec.sum())
    if n_acc > 0:
        acc_em = float((em_arr[dec & y_true_bool]).sum() / n_acc)
        acc_f1 = float((f1_arr[dec & y_true_bool]).sum() / n_acc)
    else:
        acc_em, acc_f1 = 0.0, 0.0
    return acc_em, acc_f1, float(overall_em.mean()), float(overall_f1.mean())


def _bootstrap_ci(
    y_true_bool: np.ndarray,
    dec: np.ndarray,
    probs: np.ndarray,
    em_arr: np.ndarray,
    f1_arr: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true_bool)
    stats = {
        k: []
        for k in [
            "precision", "recall", "f1", "accuracy", "coverage",
            "false_answer_rate", "false_abstention_rate",
            "accepted_exact_match", "overall_exact_match", "overall_token_f1", "auroc",
        ]
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true_bool[idx]
        dc = dec[idx]
        pr = probs[idx]
        em = em_arr[idx]
        tf = f1_arr[idx]
        if yt.sum() == 0 or (~yt).sum() == 0:
            continue
        gm = _compute_binary_gating_metrics(yt, dc)
        acc_em, _, ov_em, ov_f1 = _end_to_end_correctness(yt, dc, em, tf)
        stats["precision"].append(gm["precision"])
        stats["recall"].append(gm["recall"])
        stats["f1"].append(gm["f1"])
        stats["accuracy"].append(gm["accuracy"])
        stats["coverage"].append(gm["coverage"])
        stats["false_answer_rate"].append(gm["false_answer_rate"])
        stats["false_abstention_rate"].append(gm["false_abstention_rate"])
        stats["accepted_exact_match"].append(acc_em)
        stats["overall_exact_match"].append(ov_em)
        stats["overall_token_f1"].append(ov_f1)
        stats["auroc"].append(float(roc_auc_score(yt, pr)))

    ci_out = {}
    for k, vals in stats.items():
        arr = np.asarray(vals, dtype=float)
        ci_out[k] = (
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5)),
        )
    return ci_out


def step5_evaluate_test(data, trained_models, selected_thresholds, best_model_name, clf_threshold, bm25_threshold):
    print("\n" + "=" * 70)
    print("STEP 5: Frozen Held-Out Test Evaluation + Risk-Coverage + Bootstrap 95% CIs")
    print("=" * 70)

    test = data["test"].copy()
    X_test = test[PREDICTIVE_FEATURES]
    y_test_bool = test["is_answerable"].astype(bool).to_numpy()
    y_sys_bool = test["system_answerable"].astype(bool).to_numpy()
    has_nonempty = (test["predicted_answer"].fillna("").str.strip() != "").to_numpy()

    test["exact_match"] = test.apply(
        lambda r: best_reference_score(r["predicted_answer"], r["answers"], exact_match) if r["is_answerable"] else 0.0,
        axis=1,
    )
    test["token_f1"] = test.apply(
        lambda r: best_reference_score(r["predicted_answer"], r["answers"], token_f1) if r["is_answerable"] else 0.0,
        axis=1,
    )
    em_arr = test["exact_match"].to_numpy(dtype=float)
    f1_arr = test["token_f1"].to_numpy(dtype=float)

    best_clf = trained_models[best_model_name]
    test_probs = best_clf.predict_proba(X_test)[:, 1]
    clf_decisions = (test_probs >= clf_threshold) & has_nonempty
    bm25_scores = test["top_bm25_score"].to_numpy(dtype=float)
    bm25_decisions = (bm25_scores >= bm25_threshold) & has_nonempty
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

    # 1. Standard 3-Strategy Comparison (using the selected low-FAR classifier as "Answerability classifier")
    strategies = {
        "Always answer": (always_decisions, np.ones(len(test))),
        "BM25 threshold": (bm25_decisions, bm25_scores),
        "Answerability classifier": (clf_decisions, test_probs),
    }

    ans_mask = y_test_bool
    sys_ans_mask = y_sys_bool
    r_at_1 = float(test.loc[ans_mask, "source_passage_rank1"].mean()) if ans_mask.any() else 0.0
    r_at_5 = float(test.loc[ans_mask, "source_passage_retrieved"].mean()) if ans_mask.any() else 0.0
    raw_ans_em = float(test.loc[ans_mask, "exact_match"].mean()) if ans_mask.any() else 0.0
    raw_ans_f1 = float(test.loc[ans_mask, "token_f1"].mean()) if ans_mask.any() else 0.0
    raw_sys_em = float(test.loc[sys_ans_mask, "exact_match"].mean()) if sys_ans_mask.any() else 0.0
    raw_sys_f1 = float(test.loc[sys_ans_mask, "token_f1"].mean()) if sys_ans_mask.any() else 0.0

    comparison_rows, sys_comparison_rows, quality_rows, ci_rows = [], [], [], []
    for strat_name, (dec, score_vec) in strategies.items():
        ds_m = _compute_binary_gating_metrics(y_test_bool, dec)
        sys_m = _compute_binary_gating_metrics(y_sys_bool, dec)
        acc_em, acc_f1, ov_em, ov_f1 = _end_to_end_correctness(y_test_bool, dec, em_arr, f1_arr)
        auroc = float(roc_auc_score(y_test_bool, score_vec)) if len(np.unique(score_vec)) > 1 else 0.5
        auprc = float(average_precision_score(y_test_bool, score_vec)) if len(np.unique(score_vec)) > 1 else 0.5

        comparison_rows.append({
            "strategy": strat_name,
            **ds_m,
            "auroc": auroc,
            "auprc": auprc,
            "accepted_exact_match": acc_em,
            "accepted_token_f1": acc_f1,
            "exact_match": ov_em,
            "token_f1": ov_f1,
        })
        sys_comparison_rows.append({"strategy": strat_name, **sys_m, "exact_match": ov_em, "token_f1": ov_f1})
        quality_rows.append({
            "strategy": strat_name,
            "coverage": ds_m["coverage"],
            "accepted_exact_match": acc_em,
            "accepted_token_f1": acc_f1,
            "overall_exact_match": ov_em,
            "overall_token_f1": ov_f1,
            "raw_answerable_em": raw_ans_em,
            "raw_answerable_token_f1": raw_ans_f1,
            "raw_retrieved_answerable_em": raw_sys_em,
            "raw_retrieved_answerable_token_f1": raw_sys_f1,
        })

        cis = _bootstrap_ci(y_test_bool, dec, score_vec, em_arr, f1_arr)
        point_vals = {
            "precision": ds_m["precision"],
            "recall": ds_m["recall"],
            "f1": ds_m["f1"],
            "accuracy": ds_m["accuracy"],
            "coverage": ds_m["coverage"],
            "false_answer_rate": ds_m["false_answer_rate"],
            "false_abstention_rate": ds_m["false_abstention_rate"],
            "accepted_exact_match": acc_em,
            "overall_exact_match": ov_em,
            "overall_token_f1": ov_f1,
            "auroc": auroc,
        }
        for metric_k, pt in point_vals.items():
            lo, hi = cis[metric_k]
            ci_rows.append({
                "strategy": strat_name,
                "metric": metric_k,
                "estimate": float(pt),
                "ci95_low": lo,
                "ci95_high": hi,
            })

    comp_df = pd.DataFrame(comparison_rows)
    sys_comp_df = pd.DataFrame(sys_comparison_rows)
    qual_df = pd.DataFrame(quality_rows)
    ci_df = pd.DataFrame(ci_rows)

    comp_df.to_csv(RESULTS_DIR / "strategy_comparison.csv", index=False)
    sys_comp_df.to_csv(RESULTS_DIR / "system_answerability_comparison.csv", index=False)
    qual_df.to_csv(RESULTS_DIR / "answer_quality_by_strategy.csv", index=False)
    ci_df.to_csv(RESULTS_DIR / "bootstrap_confidence_intervals.csv", index=False)

    # 2. Full Phase 4 Model Comparison + Risk-Coverage Curves on Held-Out Test
    phase4_rows = []
    rc_rows = []

    model_scores_for_rc = {"BM25 Score": bm25_scores}
    for m_name, clf in trained_models.items():
        probs = clf.predict_proba(X_test)[:, 1]
        tau = selected_thresholds[m_name]
        dec = (probs >= tau) & has_nonempty
        ds_m = _compute_binary_gating_metrics(y_test_bool, dec)
        acc_em, acc_f1, ov_em, ov_f1 = _end_to_end_correctness(y_test_bool, dec, em_arr, f1_arr)
        auroc = float(roc_auc_score(y_test_bool, probs))
        auprc = float(average_precision_score(y_test_bool, probs))

        # Compute Risk-Coverage curve & AURC (gating risk = 1 - precision, qa_risk = 1 - accepted_em)
        cov_pts, gating_risk_pts, qa_risk_pts = [], [], []
        for t in np.unique(np.quantile(probs, np.linspace(0.0, 0.99, 100))):
            d = (probs >= t) & has_nonempty
            c_val = float(d.mean())
            if c_val <= 0.0:
                continue
            prec_val = float(y_test_bool[d].mean())
            a_em, _, _, _ = _end_to_end_correctness(y_test_bool, d, em_arr, f1_arr)
            g_risk = 1.0 - prec_val
            q_risk = 1.0 - a_em
            far_val = float(d[~y_test_bool].mean())
            cov_pts.append(c_val)
            gating_risk_pts.append(g_risk)
            qa_risk_pts.append(q_risk)
            rc_rows.append({
                "model": m_name,
                "threshold": float(t),
                "coverage": c_val,
                "precision": prec_val,
                "gating_risk": g_risk,
                "accepted_exact_match": a_em,
                "qa_risk": q_risk,
                "false_answer_rate": far_val,
            })

        # Sort ascending by coverage for trapezoidal AURC
        order_rc = np.argsort(cov_pts)
        cov_sorted = np.asarray(cov_pts)[order_rc]
        gr_sorted = np.asarray(gating_risk_pts)[order_rc]
        qr_sorted = np.asarray(qa_risk_pts)[order_rc]
        aurc_gating = float(np.trapezoid(gr_sorted, cov_sorted)) if len(cov_sorted) >= 2 else np.nan
        aurc_qa = float(np.trapezoid(qr_sorted, cov_sorted)) if len(cov_sorted) >= 2 else np.nan

        phase4_rows.append({
            "model": m_name,
            "is_selected": (m_name == best_model_name),
            "val_selected_tau": tau,
            "test_auroc": auroc,
            "test_auprc": auprc,
            "test_aurc_gating": aurc_gating,
            "test_aurc_qa": aurc_qa,
            **ds_m,
            "accepted_exact_match": acc_em,
            "accepted_token_f1": acc_f1,
            "overall_exact_match": ov_em,
            "overall_token_f1": ov_f1,
        })

    # Also store BM25 risk-coverage curve
    for bt in np.unique(np.quantile(bm25_scores, np.linspace(0.0, 0.99, 100))):
        d = (bm25_scores >= bt) & has_nonempty
        c_val = float(d.mean())
        if c_val <= 0.0:
            continue
        prec_val = float(y_test_bool[d].mean())
        a_em, _, _, _ = _end_to_end_correctness(y_test_bool, d, em_arr, f1_arr)
        rc_rows.append({
            "model": "BM25 Score",
            "threshold": float(bt),
            "coverage": c_val,
            "precision": prec_val,
            "gating_risk": 1.0 - prec_val,
            "accepted_exact_match": a_em,
            "qa_risk": 1.0 - a_em,
            "false_answer_rate": float(d[~y_test_bool].mean()),
        })

    phase4_df = pd.DataFrame(phase4_rows)
    rc_df = pd.DataFrame(rc_rows)
    phase4_df.to_csv(RESULTS_DIR / "phase4_model_test_comparison.csv", index=False)
    rc_df.to_csv(RESULTS_DIR / "risk_coverage_curves.csv", index=False)

    print(f"\nTEST RETRIEVAL (N={len(test)}, answerable={ans_mask.sum()}, system_answerable={sys_ans_mask.sum()}):")
    print(f"  Recall@1 = {r_at_1:.4f} | Recall@5 = {r_at_5:.4f}")
    print(f"  Raw Reader on Answerable: EM = {raw_ans_em:.4f} | Token F1 = {raw_ans_f1:.4f}")
    print(f"  Raw Reader when Gold Retrieved (@5): EM = {raw_sys_em:.4f} | Token F1 = {raw_sys_f1:.4f}")

    print("\n" + "=" * 70)
    print(f"STRATEGY COMPARISON ON TEST (Selected: {best_model_name}, tau={clf_threshold:.3f}):")
    print("=" * 70)
    print(comp_df[["strategy", "precision", "recall", "f1", "accuracy", "coverage", "false_answer_rate", "false_abstention_rate", "auroc", "accepted_exact_match", "exact_match", "token_f1"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("PHASE 4 MODEL COMPARISON ON TEST (All tuned ONLY on Validation for FAR <= 0.15):")
    print("=" * 70)
    print(phase4_df[["model", "val_selected_tau", "test_auroc", "test_auprc", "test_aurc_gating", "coverage", "precision", "recall", "f1", "false_answer_rate", "accepted_exact_match", "overall_exact_match"]].to_string(index=False))

    print("\nBOOTSTRAP 95% CI SUMMARY (Answerability Classifier, B=2,000):")
    print(ci_df[ci_df["strategy"] == "Answerability classifier"][["metric", "estimate", "ci95_low", "ci95_high"]].to_string(index=False))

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
    print("✓ Saved all Phase 4 evaluation CSVs (including risk-coverage curves & bootstrap 95% CIs).")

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
    data, models, thresh_map, best_name, clf_th, bm25_th = step4_feature_assembly_and_training(splits, dev_corpus)
    step5_evaluate_test(data, models, thresh_map, best_name, clf_th, bm25_th)
    if not args.skip_figures:
        print("\nGenerating figures...")
        subprocess.run([sys.executable, str(ROOT / "generate_figures.py")], check=True)
    print(f"\nAll experimental steps completed successfully in {time.time() - t_start:.1f}s.")
