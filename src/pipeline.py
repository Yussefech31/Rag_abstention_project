"""
src/pipeline.py
End-to-End Inference Pipeline for Selective Prediction & Abstention in RAG.

Stages:
1. Lexical Retrieval (BM25Okapi over indexed passage corpus)
2. Neural Reading (deepset/roberta-base-squad2 extractive span prediction)
3. 11-Dimensional Feature Extraction (retrieval dynamics + reader logit uncertainty)
4. Decision Engine (Classifier gating, BM25 threshold, or Always Answer)
"""

import os
import re
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib

# ── Logging Configuration ──────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RAGPipeline")

# ── Default Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "answerability_logreg.joblib"
DEFAULT_TEST_SPLIT = PROJECT_ROOT / "data" / "splits" / "test.csv"
DEFAULT_PASSAGES_CLEAN = PROJECT_ROOT / "data" / "processed" / "passages_clean.csv"

# ── Feature Specification (strictly aligned with 14 inference-available features) ──
BASE_FEATURES = [
    "top_bm25_score",
    "second_bm25_score",
    "bm25_score_gap",
    "mean_topk_bm25",
    "qa_score",
    "qa_no_answer_probability",
    "null_score_diff",
    "predicted_answer_length",
    "answer_nonempty",
    "question_length",
    "question_token_count",
]

FEATURES = BASE_FEATURES + [
    "span_score_margin",
    "passage_answer_agreement",
    "question_passage_overlap",
]

# ── Tokenization & Normalization Helpers ──────────────────────────────────────
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
TOKEN_SET_RE = re.compile(r"[A-Za-z0-9]+")
_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[^\w\s]")


def normalize_answer(s: str) -> str:
    """Standard SQuAD answer normalization for agreement & EM comparisons."""
    s = str(s or "").lower()
    s = _PUNCT.sub(" ", s)
    return " ".join(t for t in s.split() if t not in _ARTICLES)


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return TOKEN_PATTERN.findall(str(text).lower())


def token_set(text: str) -> set:
    """Extract set of unique alphanumeric lowercase tokens."""
    return set(TOKEN_SET_RE.findall(str(text).lower()))


def compute_candidate_aggregate_features(
    question: str,
    best_answer: str,
    candidate_preds: Optional[List[Dict[str, Any]]] = None,
    selected_context: str = "",
) -> Dict[str, float]:
    """
    Compute cross-passage and query-context interaction features identically at train and inference:
    - span_score_margin: gap between highest and second-highest non-empty candidate qa_score
    - passage_answer_agreement: fraction of candidate passages agreeing on normalized best_answer
    - question_passage_overlap: recall of unique question tokens inside selected passage context
    """
    cands = candidate_preds or []
    non_empty_scores = sorted(
        [float(c.get("qa_score", c.get("score", 0.0)) or 0.0) for c in cands if str(c.get("answer", "") or "").strip()],
        reverse=True,
    )
    if len(non_empty_scores) >= 2:
        span_score_margin = non_empty_scores[0] - non_empty_scores[1]
    elif len(non_empty_scores) == 1:
        span_score_margin = non_empty_scores[0]
    else:
        span_score_margin = 0.0

    best_norm = normalize_answer(best_answer) if str(best_answer or "").strip() else ""
    if best_norm and cands:
        agree_cnt = sum(
            1
            for c in cands
            if str(c.get("answer", "") or "").strip() and normalize_answer(c.get("answer", "")) == best_norm
        )
        passage_answer_agreement = float(agree_cnt / len(cands))
    else:
        passage_answer_agreement = 0.0

    q_tok = token_set(question)
    if q_tok and str(selected_context or "").strip():
        p_tok = token_set(selected_context)
        question_passage_overlap = float(len(q_tok & p_tok) / len(q_tok))
    else:
        question_passage_overlap = 0.0

    return {
        "span_score_margin": float(span_score_margin),
        "passage_answer_agreement": float(passage_answer_agreement),
        "question_passage_overlap": float(question_passage_overlap),
    }


def compute_qa_no_answer_probability(
    answer: str,
    qa_score: float,
    raw_no_answer_prob: Optional[float] = None,
) -> float:
    """
    Compute a consistent no-answer probability from QA reader outputs.
    Uses raw_no_answer_prob if explicitly provided by the backend; otherwise
    returns 1.0 - qa_score when the answer is empty, or 0.0 when non-empty.
    """
    if raw_no_answer_prob is not None:
        return float(raw_no_answer_prob)
    if str(answer or "").strip() == "":
        return float(1.0 - float(qa_score))
    return 0.0


def select_best_candidate(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Select the best QA candidate across retrieved passages.
    Prefers candidates with a non-empty answer span (maximizing qa_score);
    falls back to the highest-scoring candidate (empty answer) only if all are empty.
    """
    if not candidates:
        return {
            "passage_id": None,
            "answer": "",
            "qa_score": 0.0,
            "qa_no_answer_probability": 1.0,
        }

    def _score(cand: Dict[str, Any]) -> float:
        return float(cand.get("qa_score", cand.get("score", 0.0)) or 0.0)

    non_empty = [c for c in candidates if str(c.get("answer", "") or "").strip()]
    pool = non_empty if non_empty else candidates
    chosen = dict(max(pool, key=_score))

    answer = str(chosen.get("answer", "") or "").strip()
    qa_score = _score(chosen)
    raw_no_ans = chosen.get("no_answer_probability", chosen.get("qa_no_answer_probability"))

    chosen["answer"] = answer
    chosen["qa_score"] = qa_score
    chosen["qa_no_answer_probability"] = compute_qa_no_answer_probability(
        answer=answer,
        qa_score=qa_score,
        raw_no_answer_prob=raw_no_ans,
    )
    return chosen


# ── Data Classes ───────────────────────────────────────────────────────────────
@dataclass
class Passage:
    paragraph_id: str
    article_title: str
    context: str
    bm25_score: float = 0.0
    rank: int = 0


@dataclass
class RAGResult:
    question: str
    answer: Optional[str]
    abstain: bool
    status: str  # "ANSWERED" | "ABSTAINED"
    strategy: str  # "classifier" | "bm25_threshold" | "always_answer"
    decision_probability: float  # P(is_answerable)
    threshold: float
    qa_score: float
    qa_no_answer_prob: float
    top_bm25_score: float
    best_passage: Optional[Dict[str, Any]]
    retrieved_passages: List[Dict[str, Any]]
    features: Dict[str, float]
    null_score_diff: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── BM25 Retriever ─────────────────────────────────────────────────────────────
class BM25Retriever:
    """Sparse lexical retriever powered by Rank-BM25 (BM25Okapi)."""

    def __init__(self, corpus_df: Optional[pd.DataFrame] = None):
        """
        Initialize the retriever with a passage DataFrame containing:
        'paragraph_id', 'article_title', 'context'.
        """
        self.corpus: Optional[pd.DataFrame] = None
        self.index = None
        if corpus_df is not None:
            self.fit(corpus_df)

    def fit(self, corpus_df: pd.DataFrame):
        """Build the BM25 inverted index from a DataFrame of passages."""
        from rank_bm25 import BM25Okapi

        required = {"paragraph_id", "article_title", "context"}
        if not required.issubset(corpus_df.columns):
            raise ValueError(f"Corpus DataFrame must contain columns: {required}")

        self.corpus = (
            corpus_df[["paragraph_id", "article_title", "context"]]
            .drop_duplicates("paragraph_id")
            .reset_index(drop=True)
        )
        logger.info("Indexing %d unique passages with BM25Okapi...", len(self.corpus))
        tokenized_corpus = [tokenize(doc) for doc in self.corpus["context"]]
        self.index = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built successfully.")

    @classmethod
    def from_csv(cls, path: Union[str, Path]) -> "BM25Retriever":
        """Load passages from CSV and build index."""
        df = pd.read_csv(path)
        return cls(df)

    def retrieve(self, question: str, top_k: int = 5) -> List[Passage]:
        """Retrieve top-k ranked passages for a given question string."""
        if self.index is None or self.corpus is None:
            raise RuntimeError("Retriever has not been fitted with a corpus.")

        q_tokens = tokenize(question)
        if not q_tokens:
            return []

        scores = self.index.get_scores(q_tokens)
        order = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank_idx, idx in enumerate(order, start=1):
            row = self.corpus.iloc[idx]
            results.append(
                Passage(
                    paragraph_id=str(row["paragraph_id"]),
                    article_title=str(row["article_title"]),
                    context=str(row["context"]),
                    bm25_score=float(scores[idx]),
                    rank=rank_idx,
                )
            )
        return results


def decode_qa_windows(
    context: str,
    window_logits: List[Tuple[np.ndarray, np.ndarray, List[Optional[int]], List[Tuple[int, int]]]],
    max_answer_len: int = 30,
) -> Dict[str, Any]:
    """
    Decode real null score, best non-null span score, null-vs-span score difference,
    and normalized probabilities from start/end logits across sliding windows.
    """
    if not str(context or "").strip() or not window_logits:
        return {
            "answer": "",
            "qa_score": 0.0,
            "best_span_score": 0.0,
            "null_score": 0.0,
            "null_score_diff": 0.0,
            "qa_no_answer_probability": 1.0,
        }

    best_span: Optional[Dict[str, Any]] = None
    min_null_prob = 1.0
    null_logit_at_min = 0.0

    for s_log, e_log, seq_ids, offsets in window_logits:
        s_arr = np.asarray(s_log, dtype=np.float64)
        e_arr = np.asarray(e_log, dtype=np.float64)
        is_ctx = np.array([sid == 1 for sid in seq_ids], dtype=bool)
        valid_mask = is_ctx.copy()
        valid_mask[0] = True  # Keep CLS/<s> unmasked for null probability

        s_masked = np.where(valid_mask, s_arr, -1e9)
        e_masked = np.where(valid_mask, e_arr, -1e9)

        s_exp = np.exp(s_masked - s_masked.max())
        s_prob = s_exp / s_exp.sum()
        e_exp = np.exp(e_masked - e_masked.max())
        e_prob = e_exp / e_exp.sum()

        null_logit = float(s_arr[0] + e_arr[0])
        null_prob = float(s_prob[0] * e_prob[0])
        if null_prob <= min_null_prob:
            min_null_prob = null_prob
            null_logit_at_min = null_logit

        if not is_ctx.any():
            continue

        s_ctx_prob = np.where(is_ctx, s_prob, 0.0)
        e_ctx_prob = np.where(is_ctx, e_prob, 0.0)
        outer_prob = np.tril(np.triu(np.outer(s_ctx_prob, e_ctx_prob), 0), max_answer_len - 1)

        seq_len = len(s_arr)
        flat_order = np.argsort(-outer_prob.ravel())[:15]
        for flat_i in flat_order:
            si, ei = divmod(int(flat_i), seq_len)
            sc_prob = float(outer_prob[si, ei])
            if sc_prob <= 0.0:
                break
            c_start, _ = offsets[si]
            _, c_end = offsets[ei]
            if c_end <= c_start:
                continue
            ans = context[c_start:c_end].strip()
            if ans:
                span_logit = float(s_arr[si] + e_arr[ei])
                if best_span is None or sc_prob > best_span["qa_score"]:
                    best_span = {
                        "answer": ans,
                        "qa_score": sc_prob,
                        "best_span_score": span_logit,
                    }
                break

    if best_span is None:
        return {
            "answer": "",
            "qa_score": 0.0,
            "best_span_score": 0.0,
            "null_score": float(null_logit_at_min),
            "null_score_diff": 0.0,
            "qa_no_answer_probability": float(min_null_prob),
        }

    return {
        "answer": best_span["answer"],
        "qa_score": best_span["qa_score"],
        "best_span_score": best_span["best_span_score"],
        "null_score": float(null_logit_at_min),
        "null_score_diff": float(null_logit_at_min - best_span["best_span_score"]),
        "qa_no_answer_probability": float(min_null_prob),
    }


# ── Extractive QA Reader ───────────────────────────────────────────────────────
class QAReader:
    """
    Extractive Question Answering Reader using deepset/roberta-base-squad2.
    Computes exact start/end logits with sliding-window handling for long contexts
    and lazy model loading.
    """

    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        device: Optional[int] = None,
        max_length: int = 384,
        stride: int = 128,
        max_answer_len: int = 30,
        batch_size: int = 8,
    ):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.stride = stride
        self.max_answer_len = max_answer_len
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self.last_candidates: List[Dict[str, Any]] = []

    def _load_pipeline(self):
        if self._model is None or self._tokenizer is None:
            import torch
            from transformers import AutoTokenizer, AutoModelForQuestionAnswering

            if self.device is None:
                self.device = 0 if torch.cuda.is_available() else -1

            logger.info("Loading QA model: %s (device=%d)...", self.model_name, self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
            if self.device >= 0 and torch.cuda.is_available():
                self._model.to(f"cuda:{self.device}")
            self._model.eval()
            logger.info("QA Reader ready.")

    def extract_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """Run batched, sliding-window extractive QA over (question, context) pairs."""
        if not pairs:
            return []

        valid_indices = [
            idx for idx, (q, c) in enumerate(pairs)
            if str(q or "").strip() and str(c or "").strip()
        ]
        results: List[Dict[str, Any]] = [
            {
                "answer": "",
                "qa_score": 0.0,
                "best_span_score": 0.0,
                "null_score": 0.0,
                "null_score_diff": 0.0,
                "qa_no_answer_probability": 1.0,
            }
            for _ in pairs
        ]
        if not valid_indices:
            return results

        import torch
        self._load_pipeline()

        valid_pairs = [pairs[i] for i in valid_indices]
        enc = self._tokenizer(
            [str(q) for q, _ in valid_pairs],
            [str(c) for _, c in valid_pairs],
            truncation="only_second",
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )

        n_win = len(enc["input_ids"])
        sample_map = enc["overflow_to_sample_mapping"]
        order = sorted(range(n_win), key=lambda i: len(enc["input_ids"][i]))
        start_logits_all: List[Optional[np.ndarray]] = [None] * n_win
        end_logits_all: List[Optional[np.ndarray]] = [None] * n_win

        pad_id = self._tokenizer.pad_token_id if self._tokenizer.pad_token_id is not None else 1
        target_device = next(self._model.parameters()).device

        with torch.inference_mode():
            for b_start in range(0, n_win, self.batch_size):
                b_idx = order[b_start : b_start + self.batch_size]
                max_len = max(len(enc["input_ids"][i]) for i in b_idx)
                ids_batch, mask_batch = [], []
                for i in b_idx:
                    seq = enc["input_ids"][i]
                    pad_len = max_len - len(seq)
                    ids_batch.append(seq + [pad_id] * pad_len)
                    mask_batch.append([1] * len(seq) + [0] * pad_len)

                out = self._model(
                    input_ids=torch.tensor(ids_batch, dtype=torch.long, device=target_device),
                    attention_mask=torch.tensor(mask_batch, dtype=torch.long, device=target_device),
                )
                s_np = out.start_logits.detach().cpu().numpy()
                e_np = out.end_logits.detach().cpu().numpy()
                for pos, orig_i in enumerate(b_idx):
                    seq_len = len(enc["input_ids"][orig_i])
                    start_logits_all[orig_i] = s_np[pos, :seq_len]
                    end_logits_all[orig_i] = e_np[pos, :seq_len]

        per_sample: List[List[int]] = [[] for _ in valid_pairs]
        for w_idx, s_idx in enumerate(sample_map):
            per_sample[s_idx].append(w_idx)

        for local_i, orig_idx in enumerate(valid_indices):
            ctx = str(pairs[orig_idx][1])
            window_data = [
                (
                    start_logits_all[w_idx],
                    end_logits_all[w_idx],
                    enc.sequence_ids(w_idx),
                    enc["offset_mapping"][w_idx],
                )
                for w_idx in per_sample[local_i]
            ]
            results[orig_idx] = decode_qa_windows(
                context=ctx,
                window_logits=window_data,
                max_answer_len=self.max_answer_len,
            )

        return results

    def extract_answer(self, question: str, context: str) -> Dict[str, Any]:
        """Extract answer span and logit-based scores from a single context string."""
        return self.extract_batch([(question, context)])[0]

    def read_passages(self, question: str, passages: List[Passage]) -> Tuple[Dict[str, Any], Optional[Passage]]:
        """
        Evaluate question against all candidate passages and select the best answer.
        Prefers non-empty spans with highest qa_score; falls back to empty only if all are empty.
        Returns (best_pred_dict, best_passage).
        """
        if not passages:
            return {
                "answer": "",
                "qa_score": 0.0,
                "best_span_score": 0.0,
                "null_score": 0.0,
                "null_score_diff": 0.0,
                "qa_no_answer_probability": 1.0,
            }, None

        # Use subclass override if mocked in unit tests; otherwise run fast batched logits
        if type(self).extract_answer is not QAReader.extract_answer:
            preds = [dict(self.extract_answer(question, p.context)) for p in passages]
        else:
            preds = self.extract_batch([(question, p.context) for p in passages])

        candidates = []
        for res, p in zip(preds, passages):
            cand = dict(res)
            cand["_passage"] = p
            candidates.append(cand)

        self.last_candidates = [{k: v for k, v in c.items() if k != "_passage"} for c in candidates]
        best_res = select_best_candidate(candidates)
        best_p = best_res.pop("_passage", None)
        return best_res, best_p


# ── Full RAG Pipeline with Selective Abstention ───────────────────────────────
class RAGAbstentionPipeline:
    """
    Complete Retrieval-Augmented QA Pipeline equipped with Selective Prediction.

    Supports three decision strategies:
    - 'classifier': Calibrated answerability classifier over the 14 inference-available
      feature schema (validation-selected Null-Score Diff logistic calibration on
      SQuAD 2.0 dev-v2.0, tuned threshold tau = 0.55 for validation FAR <= 0.15)
    - 'bm25_threshold': Threshold heuristic on top BM25 retrieval score (tau = 9.41)
    - 'always_answer': Baseline without abstention mechanism
    """

    DEFAULT_CLASSIFIER_THRESHOLD = 0.55
    DEFAULT_BM25_THRESHOLD = 9.41

    def __init__(
        self,
        retriever: BM25Retriever,
        reader: Optional[QAReader] = None,
        model_path: Optional[Union[str, Path]] = None,
        default_strategy: str = "classifier",
        classifier_threshold: float = DEFAULT_CLASSIFIER_THRESHOLD,
        bm25_threshold: float = DEFAULT_BM25_THRESHOLD,
    ):
        self.retriever = retriever
        self.reader = reader or QAReader()
        self.default_strategy = default_strategy
        self.classifier_threshold = classifier_threshold
        self.bm25_threshold = bm25_threshold

        # Load trained classifier pipeline
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.classifier = None
        self._load_classifier()

    def _load_classifier(self):
        if self.model_path.exists():
            logger.info("Loading answerability classifier from %s", self.model_path)
            self.classifier = joblib.load(self.model_path)
        else:
            logger.warning(
                "Classifier artifact not found at %s. Classifier strategy will be unavailable until trained.",
                self.model_path,
            )

    def extract_features(
        self,
        question: str,
        retrieved_passages: List[Passage],
        qa_pred: Dict[str, Any],
        gold_passage_id: Optional[str] = None,
        candidate_preds: Optional[List[Dict[str, Any]]] = None,
        best_passage: Optional[Passage] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Extract the 14 inference-available features required by the Answerability Classifier.
        (source_passage_retrieved is excluded from the predictive feature set).
        """
        # Retrieval features
        if retrieved_passages:
            scores = [p.bm25_score for p in retrieved_passages]
            top_bm25_score = float(scores[0])
            second_bm25_score = float(scores[1]) if len(scores) > 1 else 0.0
            bm25_score_gap = top_bm25_score - second_bm25_score
            mean_topk_bm25 = float(np.mean(scores))
        else:
            top_bm25_score = 0.0
            second_bm25_score = 0.0
            bm25_score_gap = 0.0
            mean_topk_bm25 = 0.0

        # Query & Reader features
        q_text = str(question or "")
        pred_ans = str(qa_pred.get("answer", "") or "").strip()

        question_length = float(len(q_text.split()))
        predicted_answer_length = float(len(pred_ans.split()))
        qa_score = float(qa_pred.get("qa_score", 0.0))
        qa_no_answer_prob = float(qa_pred.get("qa_no_answer_probability", 0.0))
        null_score_diff = float(qa_pred.get("null_score_diff", 0.0))
        question_token_count = float(len(token_set(q_text)))
        answer_nonempty = 1.0 if len(pred_ans) > 0 else 0.0

        if candidate_preds is None:
            candidate_preds = [qa_pred] if retrieved_passages else []
        selected_ctx = (
            best_passage.context
            if best_passage is not None
            else (retrieved_passages[0].context if retrieved_passages else "")
        )
        agg = compute_candidate_aggregate_features(
            question=q_text,
            best_answer=pred_ans,
            candidate_preds=candidate_preds,
            selected_context=selected_ctx,
        )

        feat_dict = {
            "top_bm25_score": top_bm25_score,
            "second_bm25_score": second_bm25_score,
            "bm25_score_gap": bm25_score_gap,
            "mean_topk_bm25": mean_topk_bm25,
            "qa_score": qa_score,
            "qa_no_answer_probability": qa_no_answer_prob,
            "null_score_diff": null_score_diff,
            "predicted_answer_length": predicted_answer_length,
            "answer_nonempty": answer_nonempty,
            "question_length": question_length,
            "question_token_count": question_token_count,
            "span_score_margin": agg["span_score_margin"],
            "passage_answer_agreement": agg["passage_answer_agreement"],
            "question_passage_overlap": agg["question_passage_overlap"],
        }

        # Build single-row DataFrame with strict column order
        feat_df = pd.DataFrame([feat_dict], columns=FEATURES)
        return feat_df, feat_dict

    def predict(
        self,
        question: str,
        top_k: int = 5,
        strategy: Optional[str] = None,
        threshold: Optional[float] = None,
        gold_passage_id: Optional[str] = None,
    ) -> RAGResult:
        """
        Execute full end-to-end question answering with selective abstention.

        Parameters:
        -----------
        question: Input user question
        top_k: Number of passages to retrieve with BM25
        strategy: 'classifier', 'bm25_threshold', or 'always_answer'
        threshold: Custom threshold for classifier or BM25 gating
        gold_passage_id: Optional ground-truth passage identifier for diagnostics
        """
        strat = (strategy or self.default_strategy).lower()

        # Step 1: BM25 Passage Retrieval
        passages = self.retriever.retrieve(question, top_k=top_k)

        # Step 2: Extractive QA Reading
        qa_pred, best_p = self.reader.read_passages(question, passages)

        # Step 3: Feature Extraction
        feat_df, feat_dict = self.extract_features(
            question=question,
            retrieved_passages=passages,
            qa_pred=qa_pred,
            gold_passage_id=gold_passage_id,
            candidate_preds=getattr(self.reader, "last_candidates", None),
            best_passage=best_p,
        )

        # Step 4: Decision Strategy
        prob = 1.0
        abstain = False
        applied_threshold = 0.0

        if strat == "always_answer":
            abstain = False
            applied_threshold = 0.0
            prob = 1.0

        elif strat == "bm25_threshold":
            applied_threshold = threshold if threshold is not None else self.bm25_threshold
            top_score = feat_dict["top_bm25_score"]
            abstain = top_score < applied_threshold
            prob = float(top_score)

        elif strat == "classifier":
            if self.classifier is None:
                raise RuntimeError("Classifier model is not loaded. Train or specify valid model_path.")
            applied_threshold = threshold if threshold is not None else self.classifier_threshold
            prob = float(self.classifier.predict_proba(feat_df)[:, 1][0])
            abstain = prob < applied_threshold

        else:
            raise ValueError(f"Unknown strategy '{strat}'. Use 'classifier', 'bm25_threshold', or 'always_answer'.")

        raw_answer = str(qa_pred.get("answer", "") or "").strip()
        if strat == "always_answer":
            abstain = False
            final_answer = raw_answer if raw_answer else None
            status = "ANSWERED" if final_answer else "ABSTAINED"
        else:
            # Treat empty model answers as abstained if strategy accepted but no non-empty span exists
            final_answer = raw_answer if (not abstain and raw_answer) else None
            status = "ABSTAINED" if abstain or not final_answer else "ANSWERED"

        return RAGResult(
            question=question,
            answer=final_answer,
            abstain=(status == "ABSTAINED"),
            status=status,
            strategy=strat,
            decision_probability=prob,
            threshold=applied_threshold,
            qa_score=feat_dict["qa_score"],
            qa_no_answer_prob=feat_dict["qa_no_answer_probability"],
            top_bm25_score=feat_dict["top_bm25_score"],
            best_passage=asdict(best_p) if best_p else None,
            retrieved_passages=[asdict(p) for p in passages],
            features=feat_dict,
            null_score_diff=float(qa_pred.get("null_score_diff", 0.0)),
        )


# ── Convenience Pipeline Factory ───────────────────────────────────────────────
def create_pipeline(
    corpus_source: Optional[Union[str, Path, pd.DataFrame]] = None,
    model_path: Optional[Union[str, Path]] = None,
    lazy_reader: bool = True,
) -> RAGAbstentionPipeline:
    """
    Convenience factory to instantiate a ready-to-use RAGAbstentionPipeline.
    Defaults to loading all unique passages from data/processed/passages_clean.csv
    when available, falling back to data/splits/test.csv.
    """
    if corpus_source is None:
        if DEFAULT_PASSAGES_CLEAN.exists():
            logger.info("Loading full passage corpus from %s", DEFAULT_PASSAGES_CLEAN)
            corpus_df = pd.read_csv(DEFAULT_PASSAGES_CLEAN)
        elif DEFAULT_TEST_SPLIT.exists():
            logger.info("Loading test split corpus from %s", DEFAULT_TEST_SPLIT)
            corpus_df = pd.read_csv(DEFAULT_TEST_SPLIT)
        else:
            raise FileNotFoundError("Could not locate default corpus dataset in data/.")
    elif isinstance(corpus_source, (str, Path)):
        corpus_df = pd.read_csv(corpus_source)
    else:
        corpus_df = corpus_source

    retriever = BM25Retriever(corpus_df)
    reader = QAReader()
    if not lazy_reader:
        reader._load_pipeline()

    return RAGAbstentionPipeline(
        retriever=retriever,
        reader=reader,
        model_path=model_path or DEFAULT_MODEL_PATH,
    )


# ── Quick CLI Demonstration ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" RAG Abstention Pipeline — Standalone Test Run")
    print("=" * 70)

    try:
        pipeline = create_pipeline()
    except Exception as err:
        print(f"Error initializing pipeline: {err}")
        exit(1)

    test_queries = [
        "In what year did the team win the championship?",
        "What is the capital of France?",
        "Who was the prime minister of Atlantis in 1842?",  # Adversarial / unanswerable
    ]

    print("\nRunning inference on sample queries:\n")
    for q in test_queries:
        print("-" * 70)
        print(f"Query: '{q}'")
        res = pipeline.predict(q, top_k=5, strategy="classifier")
        print(f"Status:       {res.status}")
        print(f"Decision:     {'ABSTAIN (∅)' if res.abstain else res.answer}")
        print(f"P(Answerable): {res.decision_probability:.4f} (Threshold: {res.threshold})")
        print(f"Top BM25:     {res.top_bm25_score:.2f}")
        print(f"QA Score:     {res.qa_score:.4f} | No-Answer Prob: {res.qa_no_answer_prob:.4f}")
        if res.best_passage:
            print(f"Top Passage:  [{res.best_passage['article_title']}] {res.best_passage['context'][:120]}...")
    print("=" * 70)
