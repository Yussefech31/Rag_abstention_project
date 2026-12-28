"""
app.py
Interactive Streamlit Application for Selective Prediction & Abstention in RAG.

Knowing When Not to Answer: Abstention in Retrieval-Augmented Question Answering
Authors: Youssef Ech-Chahlaoui & Zouhair Fezzaz
"""

import os
import sys
from pathlib import Path
from typing import Optional
import time
import pandas as pd
import numpy as np
import streamlit as st

# Ensure repository root is in Python module path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (
    create_pipeline,
    RAGAbstentionPipeline,
    FEATURES,
    DEFAULT_PASSAGES_CLEAN,
    DEFAULT_TEST_SPLIT,
)

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Abstention Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS Styling ────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .passage-card {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 12px;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Pipeline Caching ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BM25 index & RoBERTa QA reader...")
def get_pipeline(corpus_path_str: Optional[str] = None):
    """Load and cache the RAGAbstentionPipeline for the selected corpus."""
    corpus_arg = Path(corpus_path_str) if corpus_path_str else None
    return create_pipeline(corpus_source=corpus_arg)


# ── Curated Test Examples ─────────────────────────────────────────────────────
PRESET_EXAMPLES = [
    {
        "label": "🟢 Answerable: Melbourne Airport",
        "question": "What is another name for Melbourne Airport?",
        "type": "Answerable",
        "description": "Direct factual question supported by the Melbourne Wikipedia passage.",
    },
    {
        "label": "🟢 Answerable: Historic Partnership",
        "question": "When did the partnership between Jones and Appleton end?",
        "type": "Answerable",
        "description": "Temporal extraction with clear text support in the Department_store passage.",
    },
    {
        "label": "🟢 Answerable: DATANET 1 Network",
        "question": "What was DATANET 1",
        "type": "Answerable",
        "description": "Entity definition query with high lexical overlap.",
    },
    {
        "label": "🔴 Unanswerable (Adversarial): Capital Punishment",
        "question": "How many execution methods are currently outlawed in the United States?",
        "type": "Unanswerable",
        "description": "Adversarial SQuAD 2.0 query with high BM25 match, but the text lacks the required fact.",
    },
    {
        "label": "🔴 Unanswerable (Adversarial): Comprehensive School",
        "question": "What two kinds of schools were developed in response to the costs of post-18 comprehensive school education?",
        "type": "Unanswerable",
        "description": "Passage discusses comprehensive schools, but not post-18 cost responses.",
    },
    {
        "label": "🔴 Out-of-Corpus / Zero-Evidence",
        "question": "Who was the supreme commander of the Martian fleet in the year 2341?",
        "type": "Unanswerable",
        "description": "Nonsense query completely outside the corpus to test zero-evidence handling.",
    },
]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Control Panel")

    # Strategy Selection
    st.subheader("1. Abstention Strategy")
    strategy_choice = st.radio(
        "Select Decision Mechanism:",
        options=[
            "Answerability Classifier (Recommended)",
            "BM25 Threshold Heuristic",
            "Always Answer (Baseline)",
        ],
        index=0,
        help="Choose how the pipeline decides whether to answer or abstain.",
    )

    strategy_map = {
        "Answerability Classifier (Recommended)": "classifier",
        "BM25 Threshold Heuristic": "bm25_threshold",
        "Always Answer (Baseline)": "always_answer",
    }
    selected_strategy = strategy_map[strategy_choice]

    # Threshold Controls
    st.subheader("2. Decision Threshold")
    if selected_strategy == "classifier":
        default_tau = float(RAGAbstentionPipeline.DEFAULT_CLASSIFIER_THRESHOLD)
        threshold = st.slider(
            "Confidence Threshold (tau):",
            min_value=0.05,
            max_value=0.95,
            value=default_tau,
            step=0.01,
            help=(
                "Selected on validation data (SQuAD 2.0 dev-v2.0) to maximize coverage "
                f"subject to False-Answer Rate <= 0.15 (optimal tau = {default_tau:.2f})."
            ),
        )
        st.caption(
            f"💡 **Validation-tuned threshold:** `tau = {default_tau:.2f}` "
            "(selected on validation for max coverage at FAR ≤ 0.15)."
        )
    elif selected_strategy == "bm25_threshold":
        default_bm25_tau = float(RAGAbstentionPipeline.DEFAULT_BM25_THRESHOLD)
        threshold = st.slider(
            "BM25 Score Cutoff:",
            min_value=0.0,
            max_value=50.0,
            value=default_bm25_tau,
            step=0.25,
            help=(
                "Abstain if top BM25 retrieval score is below this cutoff "
                f"(validation-tuned tau = {default_bm25_tau:.2f})."
            ),
        )
    else:
        threshold = 0.0
        st.info("The Always Answer baseline operates at 100% coverage with zero gating.")

    # Retrieval Top-k
    st.subheader("3. Retrieval Top-k")
    top_k = st.slider("Passages to retrieve (k):", min_value=1, max_value=10, value=5)

    # Corpus Selection
    st.subheader("4. Retrieval Corpus")
    corpus_options = {}
    if DEFAULT_PASSAGES_CLEAN.exists():
        corpus_options["Full SQuAD 2.0 Corpus (20,239 passages)"] = str(DEFAULT_PASSAGES_CLEAN)
    if DEFAULT_TEST_SPLIT.exists():
        corpus_options["Held-out dev-v2.0 Test Split"] = str(DEFAULT_TEST_SPLIT)
    if corpus_options:
        selected_corpus_label = st.selectbox(
            "Indexed passage collection:",
            options=list(corpus_options.keys()),
            index=0,
            help="Use the full corpus for reliable retrieval across all topics, or restrict to the held-out test split.",
        )
        selected_corpus_path = corpus_options[selected_corpus_label]
    else:
        selected_corpus_path = None

    st.markdown("---")
    st.markdown("### 🧪 Experiment Context")
    st.markdown(
        """
        - **Project:** RAG Selective Abstention  
        - **Eval Dataset:** SQuAD 2.0 `dev-v2.0` (1,500 Balanced Examples)  
        - **Splits:** 900 Train / 300 Val / 300 Test (0 article overlap)  
        - **Models:** BM25Okapi + `deepset/roberta-base-squad2` + Null-Score Diff Calibrated Classifier (14 Features)  
        - **Authors:** Youssef Ech-Chahlaoui & Zouhair Fezzaz  
        """
    )


# ── Main Content Header ───────────────────────────────────────────────────────
st.markdown(
    '<div class="main-header">🛡️ Knowing When Not to Answer: Abstention in RAG</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Selective Prediction & Hallucination Mitigation in Retrieval-Augmented Question Answering</div>',
    unsafe_allow_html=True,
)

# Load pipeline
try:
    pipeline = get_pipeline(selected_corpus_path)
    st.caption(f"📚 **Indexed Corpus:** `{len(pipeline.retriever.corpus):,}` unique passages")
except Exception as e:
    st.error(f"Failed to load pipeline: {e}")
    st.stop()


# ── Query Input Section (Form to prevent accidental re-runs) ─────────────────
col_query, col_preset = st.columns([1.6, 1.4], gap="large")

with col_preset:
    st.markdown("##### 📌 Benchmark Test Examples")
    preset_names = [ex["label"] for ex in PRESET_EXAMPLES]
    selected_preset_label = st.selectbox(
        "Load a preset test query:",
        options=preset_names,
        index=0,
    )
    current_preset = next(p for p in PRESET_EXAMPLES if p["label"] == selected_preset_label)
    st.caption(f"**Type:** `{current_preset['type']}` — *{current_preset['description']}*")

with col_query:
    st.markdown("##### 🔍 Query Input")
    default_question = current_preset["question"]

    # Use st.form to guarantee inference runs ONLY when the user clicks Submit
    with st.form("rag_query_form"):
        query_text = st.text_area(
            "Enter question:",
            value=default_question,
            height=90,
            placeholder="Type a question to evaluate...",
        )
        submit_button = st.form_submit_button("🚀 Analyze & Query Pipeline", type="primary", use_container_width=True)


# ── Inference Execution ───────────────────────────────────────────────────────
if submit_button:
    if not query_text.strip():
        st.warning("Please enter a question before running inference.")
    else:
        with st.spinner(f"Executing BM25 retrieval, RoBERTa reading, and {len(FEATURES)}-feature evaluation..."):
            start_time = time.time()
            result = pipeline.predict(
                question=query_text.strip(),
                top_k=top_k,
                strategy=selected_strategy,
                threshold=threshold,
            )
            elapsed_sec = time.time() - start_time

        st.markdown("---")

        # ── Decision Banner ───────────────────────────────────────────────────
        if result.status == "ANSWERED":
            st.success(
                f"### ✅ Pipeline Decision: ANSWER ACCEPTED\n\n"
                f"**Extracted Answer:** `{result.answer}`\n\n"
                f"*The model judged the evidence sufficient with decision confidence **{result.decision_probability:.4f}** (Threshold: {result.threshold:.2f}).*",
                icon="✅",
            )
        else:
            # Differentiate gating rejection vs. empty span from reader
            if selected_strategy == "always_answer":
                reason_text = (
                    f"**Strategy Note:** You selected **Always Answer (Baseline)**, which does not gate or withhold queries "
                    f"(Threshold: `{result.threshold:.2f}`). However, the RoBERTa reader found **no answer span** "
                    f"in the top-{top_k} retrieved Wikipedia passages (it assigned high confidence to the empty/impossible span). "
                    f"Because the text does not contain the answer, no answer text could be returned."
                )
            elif selected_strategy == "bm25_threshold":
                reason_text = (
                    f"**Gating Reason:** Top BM25 retrieval score was **{result.top_bm25_score:.2f}**, which is below "
                    f"the BM25 cutoff threshold of **{result.threshold:.2f}**."
                )
            else:  # classifier
                if result.decision_probability < result.threshold:
                    reason_text = (
                        f"**Gating Reason:** The Answerability Classifier predicted $P(\\text{{is\\_answerable}}) = "
                        f"\\mathbf{{{result.decision_probability:.4f}}}$, which falls below the decision threshold $\\tau = \\mathbf{{{result.threshold:.2f}}}$. "
                        f"The answer was withheld to prevent an overconfident hallucination."
                    )
                else:
                    reason_text = (
                        f"**Reader Note:** The classifier allowed answering ($P = {result.decision_probability:.4f} \\ge {result.threshold:.2f}$), "
                        f"but the neural reader extracted an empty span from the retrieved context."
                    )

            st.warning(
                f"### 🛑 Pipeline Decision: NO ANSWER RETURNED (∅)\n\n"
                f"{reason_text}",
                icon="🛑",
            )

        # ── Metric Cards ──────────────────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Pipeline Status", result.status)
        with m2:
            st.metric("P(Is Answerable)", f"{result.decision_probability:.3f}")
        with m3:
            st.metric("Decision Cutoff (tau)", f"{result.threshold:.2f}")
        with m4:
            st.metric("Top BM25 Score", f"{result.top_bm25_score:.2f}")
        with m5:
            st.metric("Latency", f"{elapsed_sec:.2f}s")

        # ── Detailed Tabs ─────────────────────────────────────────────────────
        tab_features, tab_passages, tab_benchmark = st.tabs(
            [f"📊 {len(FEATURES)} Engineered Features", "📚 Retrieved Passages (Top-k)", "📈 Empirical Test Benchmark"]
        )

        with tab_features:
            st.markdown(f"#### {len(FEATURES)}-Dimensional Operational Feature Vector")
            st.markdown(
                "Features are strictly inference-available (derived solely from query, BM25 retrieval, and RoBERTa logits/confidence)."
            )

            feat_dict = result.features
            feat_df = pd.DataFrame(
                [
                    {
                        "Feature Name": k,
                        "Value": round(v, 4) if pd.notna(v) else "N/A",
                        "Category": "Retrieval (BM25)" if "bm25" in k else "Reader / Query",
                        "Description": (
                            "Highest BM25 score among top-k" if k == "top_bm25_score" else
                            "Second highest BM25 score" if k == "second_bm25_score" else
                            "Score margin (top - second)" if k == "bm25_score_gap" else
                            "Mean BM25 score across top-k" if k == "mean_topk_bm25" else
                            "RoBERTa probability of best non-empty span" if k == "qa_score" else
                            "RoBERTa [CLS] null probability from start/end logits" if k == "qa_no_answer_probability" else
                            "Logit margin (null_score - best_span_score; negative = answerable)" if k == "null_score_diff" else
                            "Word count of predicted span" if k == "predicted_answer_length" else
                            "Indicator whether predicted span is non-empty" if k == "answer_nonempty" else
                            "Word count of question" if k == "question_length" else
                            "Unique alphanumeric token count in question" if k == "question_token_count" else
                            "Top non-empty vs. runner-up passage QA score margin" if k == "span_score_margin" else
                            "Fraction of top-k passages agreeing on normalized answer" if k == "passage_answer_agreement" else
                            "Question-to-selected-passage token Jaccard/overlap ratio"
                        ),
                    }
                    for k, v in feat_dict.items()
                ]
            )

            col_table, col_chart = st.columns([1.3, 1.7], gap="medium")
            with col_table:
                st.dataframe(
                    feat_df[["Feature Name", "Value", "Category", "Description"]],
                    use_container_width=True,
                    hide_index=True,
                )

            with col_chart:
                st.markdown("##### Model Probability Signals")
                prob_chart_data = pd.DataFrame({
                    "Signal": ["RoBERTa QA Score", "Derived No-Answer Prob", "LogReg P(Answerable)"],
                    "Probability": [
                        feat_dict.get("qa_score", 0.0),
                        feat_dict.get("qa_no_answer_probability", 0.0),
                        result.decision_probability,
                    ],
                }).set_index("Signal")
                st.bar_chart(prob_chart_data)

        with tab_passages:
            st.markdown(f"#### Top-{len(result.retrieved_passages)} Retrieved Contexts")
            if not result.retrieved_passages:
                st.info("No passages were retrieved.")
            else:
                for p in result.retrieved_passages:
                    is_best = (
                        result.best_passage is not None
                        and p["paragraph_id"] == result.best_passage["paragraph_id"]
                    )
                    border_color = "#10B981" if is_best else "#3B82F6"
                    best_tag = " ⭐ (Selected by RoBERTa Reader)" if is_best else ""

                    st.markdown(
                        f"""
                        <div style="border-left: 5px solid {border_color}; background-color: #F8FAFC; padding: 12px; margin-bottom: 12px; border-radius: 6px;">
                            <div style="display: flex; justify-content: space-between; font-weight: 600; color: #1E293B;">
                                <span>Rank #{p['rank']} — Article: {p['article_title']}{best_tag}</span>
                                <span style="color: #2563EB;">BM25 Score: {p['bm25_score']:.2f}</span>
                            </div>
                            <p style="margin-top: 8px; color: #334155; font-size: 0.95rem; line-height: 1.5;">{p['context']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with tab_benchmark:
            st.markdown("#### Test Set Comparative Evaluation (Dynamically Loaded)")
            st.markdown(
                "Results loaded from `results/strategy_comparison.csv` on the strictly held-out SQuAD 2.0 `dev-v2.0` test split "
                "(300 examples across 7 unseen articles: 150 answerable, 150 unanswerable):"
            )

            sc_path = PROJECT_ROOT / "results" / "strategy_comparison.csv"
            if sc_path.exists():
                actual_sc = pd.read_csv(sc_path)
                display_cols = [
                    c for c in [
                        "strategy",
                        "precision",
                        "recall",
                        "f1",
                        "accuracy",
                        "coverage",
                        "false_answer_rate",
                        "false_abstention_rate",
                        "auroc",
                        "accepted_exact_match",
                        "exact_match",
                        "token_f1",
                    ]
                    if c in actual_sc.columns
                ]
                st.dataframe(actual_sc[display_cols], use_container_width=True, hide_index=True)
            else:
                st.info("Evaluation results file `results/strategy_comparison.csv` not yet generated. Run `scripts/run_experiments.py`.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Knowing When Not to Answer — RAG Selective Abstention | Youssef Ech-Chahlaoui & Zouhair Fezzaz</small></center>",
    unsafe_allow_html=True,
)
