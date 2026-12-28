"""
tests/test_pipeline.py
Unit tests for RAG pipeline decisions, empty retrieval handling, and feature consistency.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.pipeline import (
    RAGAbstentionPipeline,
    RAGResult,
    Passage,
    BM25Retriever,
    QAReader,
    FEATURES,
    create_pipeline,
    select_best_candidate,
    compute_qa_no_answer_probability,
    decode_qa_windows,
)


class MockRetriever:
    """Mock retriever returning predetermined passages."""

    def __init__(self, passages=None):
        self.passages = passages if passages is not None else []

    def retrieve(self, question, top_k=5):
        return self.passages[:top_k]


class MockReader:
    """Mock reader returning predetermined QA outputs."""

    def __init__(self, answer="Paris", qa_score=0.92, no_answer_prob=0.04):
        self.answer = answer
        self.qa_score = qa_score
        self.no_answer_prob = no_answer_prob

    def read_passages(self, question, passages):
        if not passages:
            return {"answer": "", "qa_score": 0.0, "qa_no_answer_probability": 1.0}, None
        best_p = passages[0]
        return {
            "answer": self.answer,
            "qa_score": self.qa_score,
            "qa_no_answer_probability": self.no_answer_prob,
        }, best_p


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):
        self.sample_passages = [
            Passage(paragraph_id="p1", article_title="France", context="Paris is the capital of France.", bm25_score=22.5, rank=1),
            Passage(paragraph_id="p2", article_title="Europe", context="France is in Europe.", bm25_score=14.0, rank=2),
        ]
        self.retriever = MockRetriever(self.sample_passages)
        self.reader = MockReader(answer="Paris", qa_score=0.90, no_answer_prob=0.05)
        self.pipe = RAGAbstentionPipeline(
            retriever=self.retriever,
            reader=self.reader,
            bm25_threshold=15.0,
            classifier_threshold=0.30,
        )

    def test_empty_retrieval_handling(self):
        """When no passages are retrieved, pipeline should abstain cleanly without raising exceptions."""
        empty_retriever = MockRetriever(passages=[])
        pipe = RAGAbstentionPipeline(retriever=empty_retriever, reader=self.reader)
        res = pipe.predict("What is the capital of France?", top_k=5, strategy="always_answer")

        self.assertIsInstance(res, RAGResult)
        self.assertTrue(res.abstain)
        self.assertEqual(res.status, "ABSTAINED")
        self.assertIsNone(res.answer)
        self.assertEqual(len(res.retrieved_passages), 0)

    def test_always_answer_strategy(self):
        """Always answer baseline should accept non-empty answers regardless of threshold."""
        res = self.pipe.predict("What is the capital of France?", strategy="always_answer")
        self.assertEqual(res.status, "ANSWERED")
        self.assertEqual(res.answer, "Paris")
        self.assertFalse(res.abstain)

    def test_bm25_threshold_strategy_accept(self):
        """BM25 score 22.5 >= threshold 15.0 should accept answer."""
        res = self.pipe.predict("What is the capital of France?", strategy="bm25_threshold", threshold=15.0)
        self.assertEqual(res.status, "ANSWERED")
        self.assertEqual(res.answer, "Paris")
        self.assertFalse(res.abstain)

    def test_bm25_threshold_strategy_abstain(self):
        """BM25 score 22.5 < threshold 30.0 should abstain."""
        res = self.pipe.predict("What is the capital of France?", strategy="bm25_threshold", threshold=30.0)
        self.assertEqual(res.status, "ABSTAINED")
        self.assertIsNone(res.answer)
        self.assertTrue(res.abstain)

    def test_feature_consistency_with_model_if_present(self):
        """If answerability_logreg.joblib exists, its expected features must match FEATURES exactly."""
        model_path = Path(__file__).resolve().parents[1] / "models" / "answerability_logreg.joblib"
        if model_path.exists():
            model = joblib.load(model_path)
            # The model pipeline imputer or scaler learns feature names
            imputer = model.named_steps["imputer"]
            if hasattr(imputer, "feature_names_in_"):
                model_features = list(imputer.feature_names_in_)
                self.assertEqual(FEATURES, model_features)

    def test_select_best_candidate_prefers_non_empty_span(self):
        """Non-empty span ('Tullamarine Airport', 0.60) must beat empty span ('', 0.99)."""
        passages = [
            Passage(paragraph_id="p_empty", article_title="Melbourne", context="ctx1", bm25_score=20.0, rank=1),
            Passage(paragraph_id="p_ans", article_title="Melbourne", context="ctx2", bm25_score=18.0, rank=2),
        ]

        class FakeQAReader(QAReader):
            def extract_answer(self, question, context):
                if context == "ctx1":
                    return {
                        "answer": "",
                        "qa_score": 0.99,
                        "qa_no_answer_probability": compute_qa_no_answer_probability("", 0.99),
                    }
                return {
                    "answer": "Tullamarine Airport",
                    "qa_score": 0.60,
                    "qa_no_answer_probability": compute_qa_no_answer_probability("Tullamarine Airport", 0.60),
                }

        fake_reader = FakeQAReader()
        best_pred, best_p = fake_reader.read_passages("What is another name for Melbourne Airport?", passages)
        self.assertEqual(best_pred["answer"], "Tullamarine Airport")
        self.assertAlmostEqual(best_pred["qa_score"], 0.60)
        self.assertAlmostEqual(best_pred["qa_no_answer_probability"], 0.0)
        self.assertEqual(best_p.paragraph_id, "p_ans")

        # Also check helper directly with minimal dicts
        direct = select_best_candidate([
            {"answer": "", "qa_score": 0.99},
            {"answer": "Tullamarine Airport", "qa_score": 0.60},
        ])
        self.assertEqual(direct["answer"], "Tullamarine Airport")
        self.assertAlmostEqual(direct["qa_no_answer_probability"], 0.0)

    def test_all_empty_candidates_abstain(self):
        """When all passages return empty answers, answer stays empty and pipeline abstains."""
        passages = [
            Passage(paragraph_id="p1", article_title="A", context="c1", bm25_score=15.0, rank=1),
            Passage(paragraph_id="p2", article_title="B", context="c2", bm25_score=10.0, rank=2),
        ]

        class AllEmptyReader(QAReader):
            def extract_answer(self, question, context):
                sc = 0.95 if context == "c1" else 0.70
                return {
                    "answer": "",
                    "qa_score": sc,
                    "qa_no_answer_probability": compute_qa_no_answer_probability("", sc),
                }

        pipe = RAGAbstentionPipeline(retriever=MockRetriever(passages), reader=AllEmptyReader())
        res = pipe.predict("Unknown question?", strategy="always_answer")
        self.assertIsNone(res.answer)
        self.assertEqual(res.status, "ABSTAINED")
        self.assertTrue(res.abstain)
        self.assertAlmostEqual(res.qa_no_answer_prob, 1.0 - 0.95)

    def test_always_answer_with_non_empty_span_is_answered(self):
        """always_answer with at least one non-empty candidate span must return status ANSWERED."""
        passages = [
            Passage(paragraph_id="p1", article_title="Melbourne", context="wrong", bm25_score=21.0, rank=1),
            Passage(paragraph_id="p2", article_title="Melbourne", context="right", bm25_score=19.0, rank=2),
        ]

        class FakeMixedReader(QAReader):
            def extract_answer(self, question, context):
                if context == "wrong":
                    return {"answer": "", "qa_score": 0.99, "qa_no_answer_probability": 0.01}
                return {"answer": "Tullamarine Airport", "qa_score": 0.60, "qa_no_answer_probability": 0.0}

        pipe = RAGAbstentionPipeline(retriever=MockRetriever(passages), reader=FakeMixedReader())
        res = pipe.predict("What is another name for Melbourne Airport?", strategy="always_answer")
        self.assertEqual(res.status, "ANSWERED")
        self.assertEqual(res.answer, "Tullamarine Airport")
        self.assertFalse(res.abstain)

    def test_decode_qa_windows_computes_real_null_and_span_scores(self):
        """Logit decoder must compute non-zero null_score, best_span_score, null_score_diff, and sliding-window span."""
        # Two sliding windows for a long context: window 0 has high CLS null logit, window 1 has high span logit
        ctx = "Filler prefix text. " * 5 + "Tullamarine Airport"
        ans_start = ctx.index("Tullamarine Airport")
        ans_end = ans_start + len("Tullamarine Airport")

        # Window 0: 5 tokens [CLS, q, SEP, ctx0, ctx1]; CLS dominates (+5 + +5 = 10)
        w0_s = np.array([5.0, -5.0, -5.0, 0.0, 0.0])
        w0_e = np.array([5.0, -5.0, -5.0, 0.0, 0.0])
        w0_seq = [None, 0, None, 1, 1]
        w0_off = [(0, 0), (0, 0), (0, 0), (0, 6), (7, 13)]

        # Window 1: 5 tokens [CLS, q, SEP, Tullamarine, Airport]; span (3,4) dominates (+6 + +6 = 12 vs CLS -3 + -3 = -6)
        w1_s = np.array([-3.0, -5.0, -5.0, 6.0, -1.0])
        w1_e = np.array([-3.0, -5.0, -5.0, -1.0, 6.0])
        w1_seq = [None, 0, None, 1, 1]
        w1_off = [(0, 0), (0, 0), (0, 0), (ans_start, ans_start + 11), (ans_start + 12, ans_end)]

        out = decode_qa_windows(
            ctx,
            [(w0_s, w0_e, w0_seq, w0_off), (w1_s, w1_e, w1_seq, w1_off)],
        )
        self.assertEqual(out["answer"], "Tullamarine Airport")
        self.assertAlmostEqual(out["best_span_score"], 12.0)
        self.assertAlmostEqual(out["null_score"], -6.0)
        self.assertAlmostEqual(out["null_score_diff"], -18.0)
        self.assertGreater(out["qa_score"], 0.99)
        self.assertLess(out["qa_no_answer_probability"], 0.01)

    def test_qa_reader_does_not_swallow_runtime_errors(self):
        """Model/runtime failures must raise instead of silently returning 'no answer'."""
        reader = QAReader()

        class FakeTokenizer:
            pad_token_id = 1

            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": [[0, 10, 2, 20, 2]],
                    "overflow_to_sample_mapping": [0],
                    "offset_mapping": [[(0, 0), (0, 3), (0, 0), (0, 4), (0, 0)]],
                }

        class BrokenModel:
            def parameters(self):
                raise RuntimeError("Simulated inference crash")

        reader._tokenizer = FakeTokenizer()
        reader._model = BrokenModel()
        with self.assertRaises(RuntimeError):
            reader.extract_answer("Who?", "Some context.")


if __name__ == "__main__":
    unittest.main()
