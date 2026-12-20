"""Phase 9: Streamlit Dashboard for RAG Answer Quality Lab — UrSpayce AI Labs."""

from pathlib import Path
import sys
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.dashboard_data import (
    NOT_EVALUATED_TEXT,
    classify_evaluation_status,
    filter_dataset_rows,
    filter_evaluation_rows,
    format_ratio_metric,
    is_gemini_configured,
    list_evaluation_runs,
    load_dataset_explorer_rows,
    load_evaluation_run,
    load_example_questions,
    load_overview_stats,
    load_topk_comparison,
)
from src.config import (
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    EVALUATION_RESULTS_DIR,
    FAISS_INDEX_PATH,
    INSUFFICIENT_CONTEXT_MESSAGE,
)
from src.llm_client import GeminiClient, LLMConfigurationError, LLMGenerationError
from src.rag_pipeline import RAGPipeline
from src.retriever import SemanticRetriever

NAV_SECTIONS = [
    "Project Overview",
    "Ask AI",
    "Retrieval Explorer",
    "Evaluation Dashboard",
    "Dataset Explorer",
    "About Project",
]


def _inject_custom_styles() -> None:
    """Apply clean dark-theme styling and subtle card accents."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid #334155;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            color: #F8FAFC;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #38BDF8;
            font-size: 0.98rem;
            font-weight: 500;
        }
        .arch-flow {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
            padding: 1rem;
            border-radius: 10px;
            background-color: #111827;
            border: 1px solid #1F2937;
            margin: 0.75rem 0 1rem 0;
        }
        .arch-step {
            padding: 0.45rem 0.85rem;
            border-radius: 8px;
            background-color: #1E293B;
            border: 1px solid #38BDF8;
            color: #F8FAFC;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .arch-arrow {
            color: #38BDF8;
            font-weight: 700;
            font-size: 1.05rem;
        }
        .answer-card {
            padding: 1rem 1.2rem;
            border-radius: 10px;
            background-color: #0F172A;
            border-left: 4px solid #38BDF8;
            border-top: 1px solid #1E293B;
            border-right: 1px solid #1E293B;
            border-bottom: 1px solid #1E293B;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading Sentence Transformer model and FAISS index...")
def get_cached_retriever() -> SemanticRetriever:
    """Cache the embedding model and FAISS index across UI interactions."""
    return SemanticRetriever()


def _load_retriever_safe() -> tuple[SemanticRetriever | None, str | None]:
    """Return cached SemanticRetriever or a user-friendly missing-index message."""
    try:
        return get_cached_retriever(), None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unable to initialize semantic retriever: {exc}"


def _render_header() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>RAG Answer Quality Lab</h1>
            <p>UrSpayce AI Labs | Retrieval-Augmented Generation Evaluation System</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_project_overview() -> None:
    """Render actual repository and latest evaluation metrics."""
    st.subheader("Project Overview")
    stats = load_overview_stats()

    row1 = st.columns(4)
    row1[0].metric("Educational Documents", stats["total_documents"])
    row1[1].metric("PDF Documents", stats["pdf_documents"])
    row1[2].metric("TXT Documents", stats["txt_documents"])
    row1[3].metric("Processed Chunks", stats["total_chunks"])

    row2 = st.columns(4)
    row2[0].metric("Indexed Vectors (FAISS)", stats["total_vectors"])
    row2[1].metric("Evaluation Questions", stats["total_evaluation_questions"])

    hit_rate_display = format_ratio_metric(stats["retrieval_hit_rate"])
    hit_label = (
        f"Retrieval Hit-Rate (Top-{stats['evaluation_top_k']})"
        if stats["evaluation_top_k"]
        else "Retrieval Hit-Rate"
    )
    row2[2].metric(hit_label, hit_rate_display)
    row2[3].metric(
        "Average Faithfulness Score",
        format_ratio_metric(stats["average_faithfulness_score"]),
    )

    if not stats["vector_store_ready"]:
        st.warning(
            "FAISS vector store is not built yet. Run `python -m src.vector_store` to index chunks."
        )
    if stats["latest_evaluation_file"]:
        st.caption(
            f"Loaded evaluation metrics from `{stats['latest_evaluation_file']}` | "
            f"Embedding model: `{stats['embedding_model']}` | Words indexed: `{stats['total_words']:,}`"
        )
    else:
        st.info(
            "No evaluation results found in `evaluation/results/` yet. "
            "Run `python -m evaluation.run_evaluation --mode retrieval --top-k 5` to populate metrics."
        )

    st.markdown("### RAG Architecture Pipeline")
    st.markdown(
        """
        <div class="arch-flow">
            <span class="arch-step">1. User Question</span>
            <span class="arch-arrow">→</span>
            <span class="arch-step">2. Query Embedding (MiniLM)</span>
            <span class="arch-arrow">→</span>
            <span class="arch-step">3. FAISS Vector Retrieval</span>
            <span class="arch-arrow">→</span>
            <span class="arch-step">4. Context Construction [S1..Sk]</span>
            <span class="arch-arrow">→</span>
            <span class="arch-step">5. Gemini Grounded Generation</span>
            <span class="arch-arrow">→</span>
            <span class="arch-step">6. Grounded Answer & Citations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "Every answer is restricted to retrieved educational chunks so faithfulness can be "
        "audited independently from retrieval accuracy."
    )


def render_ask_ai() -> None:
    """Render interactive question-answering grounded via RAGPipeline."""
    st.subheader("Ask AI (Grounded RAG Question Answering)")

    if "ask_history" not in st.session_state:
        st.session_state["ask_history"] = []
    if "ask_input" not in st.session_state:
        st.session_state["ask_input"] = ""

    gemini_ok, configured_model = is_gemini_configured()
    if not gemini_ok:
        st.warning(
            "GEMINI_API_KEY is not configured in Streamlit Secrets, `.env`, or environment variables. "
            "Add it in Streamlit Cloud App Settings -> Secrets (or local `.env`) to enable live Gemini answers."
        )

    retriever, retriever_err = _load_retriever_safe()
    if retriever_err:
        st.error(
            f"Vector store unavailable: {retriever_err}\n\n"
            "Build it with: `python -m src.vector_store`"
        )

    st.markdown("**Example dataset questions:**")
    examples = load_example_questions(limit=6)
    ex_cols = st.columns(3)
    for idx, ex_q in enumerate(examples):
        if ex_cols[idx % 3].button(ex_q, key=f"ex_btn_{idx}", use_container_width=True):
            st.session_state["ask_input"] = ex_q

    question = st.text_area(
        "Enter your Machine Learning question",
        key="ask_input",
        height=90,
        placeholder="e.g., What is the bias-variance tradeoff in machine learning?",
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    top_k = ctrl_col1.slider("Top-K Chunks to Retrieve", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    ask_clicked = ctrl_col2.button("Ask Question", type="primary", use_container_width=True)
    clear_clicked = ctrl_col3.button("Clear History", use_container_width=True)

    if clear_clicked:
        st.session_state["ask_history"] = []
        st.rerun()

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a non-empty Machine Learning question.")
        elif retriever is None:
            st.error("Cannot run RAG without a loaded FAISS vector store.")
        elif not gemini_ok:
            st.error(
                "Missing GEMINI_API_KEY. Set it in Streamlit Secrets or `.env` (never exposed here) "
                "or use Retrieval Explorer to inspect retrieved passages without an LLM."
            )
        else:
            with st.spinner(f"Retrieving Top-{top_k} chunks and generating grounded answer ({configured_model})..."):
                try:
                    llm_client = GeminiClient(model_name=configured_model)
                    pipeline = RAGPipeline(retriever=retriever, llm_client=llm_client)
                    result = pipeline.answer_question(question=question.strip(), top_k=top_k)
                    st.session_state["ask_history"].insert(0, result)
                except LLMConfigurationError as exc:
                    st.error(f"Configuration error: {exc}")
                except LLMGenerationError as exc:
                    st.error(f"Gemini API error (rate limit / network / timeout): {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error during RAG execution: {exc}")

    for idx, entry in enumerate(st.session_state["ask_history"]):
        st.markdown("---")
        st.markdown(f"**Question:** {entry['question']}")
        is_insufficient = entry["answer"].strip() == INSUFFICIENT_CONTEXT_MESSAGE
        if is_insufficient:
            st.warning(entry["answer"])
        else:
            st.markdown(
                f'<div class="answer-card">{entry["answer"]}</div>',
                unsafe_allow_html=True,
            )

        lat_cols = st.columns(4)
        lat_cols[0].metric("Retrieval Latency", f"{entry['retrieval_latency']:.3f} s")
        lat_cols[1].metric("Generation Latency", f"{entry['generation_latency']:.3f} s")
        lat_cols[2].metric("Total Response Time", f"{entry['total_latency']:.3f} s")
        lat_cols[3].metric("Model", entry.get("model_name", configured_model))

        if entry.get("sources"):
            st.markdown("**Retrieved Document Citations & Similarity Scores:**")
            src_df = pd.DataFrame(
                [
                    {
                        "Citation": f"[{s['citation_id']}]",
                        "Source Document": s["source_filename"],
                        "Topic": s["topic"],
                        "Chunk ID": s["chunk_id"],
                        "Similarity Score": s["similarity_score"],
                    }
                    for s in entry["sources"]
                ]
            )
            st.dataframe(src_df, use_container_width=True, hide_index=True)

        with st.expander(f"Inspect Retrieved Context ({len(entry.get('retrieved_chunks', []))} chunks)", expanded=(idx == 0)):
            if entry.get("context_text"):
                st.text(entry["context_text"])
            else:
                st.write("No chunks retrieved.")


def render_retrieval_explorer() -> None:
    """Render semantic retrieval inspector without calling Gemini."""
    st.subheader("Retrieval Explorer (Vector Search Only)")
    st.info(
        "Note: Returned similarity scores are cosine similarities between normalized "
        "Sentence Transformer vectors in [-1.0, 1.0]. They measure geometric closeness "
        "in embedding space and are **not** calibrated confidence probabilities."
    )

    retriever, retriever_err = _load_retriever_safe()
    if retriever_err:
        st.error(
            f"Vector store unavailable: {retriever_err}\n\n"
            "Build it with: `python -m src.vector_store`"
        )
        return

    query = st.text_input(
        "Search query",
        placeholder="e.g., How does gradient descent update model parameters?",
    )
    c1, c2 = st.columns([3, 1])
    top_k = c1.slider("Top-K results", min_value=1, max_value=10, value=5, key="ret_topk")
    search_clicked = c2.button("Search", type="primary", use_container_width=True)

    if search_clicked:
        if not query.strip():
            st.warning("Please enter a non-empty search query.")
            return
        try:
            response = retriever.retrieve(query=query.strip(), top_k=top_k)
        except Exception as exc:
            st.error(f"Retrieval failed: {exc}")
            return

        m1, m2, m3 = st.columns(3)
        m1.metric("Retrieval Latency", f"{response['latency_ms']:.2f} ms")
        m2.metric("Chunks Returned", response["num_results"])
        m3.metric("Indexed Chunks", response["total_indexed_chunks"])

        if not response["results"]:
            st.warning("No matching chunks returned.")
            return

        for res in response["results"]:
            score = float(res["similarity_score"])
            progress_val = max(0.0, min(1.0, score))
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                h1.markdown(
                    f"**Rank #{res['rank']}** — `{res['source_filename']}` "
                    f"(`{res['chunk_id']}`)"
                )
                h2.markdown(f"**Similarity:** `{score:.4f}`")
                st.progress(progress_val, text=f"Topic: {res['topic']} | Cosine similarity: {score:.4f}")
                preview = " ".join(res["chunk_text"].split())
                if len(preview) > 260:
                    preview = preview[:257].rstrip() + "..."
                st.write(preview)
                with st.expander("View Full Chunk Text"):
                    st.write(res["chunk_text"])


def render_evaluation_dashboard() -> None:
    """Render Phase 8 retrieval and faithfulness evaluation metrics and interactive charts."""
    st.subheader("Evaluation Dashboard")
    runs = list_evaluation_runs()
    if not runs:
        st.warning(
            "No evaluation runs found in `evaluation/results/`. "
            "Run `python -m evaluation.run_evaluation --mode retrieval --top-k 5` first."
        )
        return

    run_labels = {p.name: p for p in runs}
    selected_name = st.selectbox("Select Evaluation Run", list(run_labels.keys()))
    selected_json_path = run_labels[selected_name]
    payload = load_evaluation_run(selected_json_path)
    if not payload:
        st.error(f"Could not parse `{selected_json_path}`.")
        return

    rm = payload.get("retrieval_metrics") or {}
    fm = payload.get("faithfulness_metrics")
    results = payload.get("results", [])

    avg_gen_latency = (
        f"{fm['avg_generation_latency_s']:.2f} s"
        if isinstance(fm, dict) and fm.get("avg_generation_latency_s") is not None
        else NOT_EVALUATED_TEXT
    )
    avg_faith = format_ratio_metric(
        fm.get("average_faithfulness_score") if isinstance(fm, dict) else None
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hit@1", format_ratio_metric(rm.get("hit_at_1")))
    c2.metric("Hit@3", format_ratio_metric(rm.get("hit_at_3")))
    c3.metric("Hit@5", format_ratio_metric(rm.get("hit_at_5")))
    c4.metric("MRR", format_ratio_metric(rm.get("mrr")))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Average Faithfulness", avg_faith)
    c6.metric(
        "Avg Retrieval Latency",
        f"{rm.get('avg_retrieval_latency_ms', 0.0):.2f} ms",
    )
    c7.metric("Avg Generation Latency", avg_gen_latency)
    c8.metric("Total Evaluated Questions", rm.get("total_questions", len(results)))

    # Interactive Charts Row 1: Hit@1/3/5 & Topic-wise Performance
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Hit@1 vs Hit@3 vs Hit@5 & MRR")
        hit_df = pd.DataFrame(
            [
                {"Metric": "Hit@1", "Score": rm.get("hit_at_1", 0.0)},
                {"Metric": "Hit@3", "Score": rm.get("hit_at_3", 0.0)},
                {"Metric": "Hit@5", "Score": rm.get("hit_at_5", 0.0)},
                {"Metric": "MRR", "Score": rm.get("mrr", 0.0)},
            ]
        )
        chart_hit = (
            alt.Chart(hit_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#38BDF8")
            .encode(
                x=alt.X("Metric:N", sort=["Hit@1", "Hit@3", "Hit@5", "MRR"]),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                tooltip=["Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart_hit, use_container_width=True)

    with ch2:
        st.markdown("#### Topic-Wise Retrieval Performance (Hit@5 & MRR)")
        topic_bd = rm.get("topic_breakdown") or {}
        if topic_bd:
            topic_df = pd.DataFrame(
                [
                    {
                        "Topic": topic,
                        "Hit@5": vals["hit_at_5"],
                        "MRR": vals["mrr"],
                        "Queries": vals["count"],
                    }
                    for topic, vals in topic_bd.items()
                ]
            ).sort_values("Hit@5", ascending=True)
            chart_topic = (
                alt.Chart(topic_df)
                .mark_bar(color="#22C55E")
                .encode(
                    y=alt.Y("Topic:N", sort="-x"),
                    x=alt.X("Hit@5:Q", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["Topic", "Queries", alt.Tooltip("Hit@5:Q", format=".3f"), alt.Tooltip("MRR:Q", format=".3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(chart_topic, use_container_width=True)
        else:
            st.info("No topic breakdown available.")

    # Interactive Charts Row 2: Retrieval Latency & Top-K Comparison
    ch3, ch4 = st.columns(2)
    with ch3:
        st.markdown("#### Per-Query Retrieval Latency (ms)")
        lat_df = pd.DataFrame(
            [
                {
                    "Question ID": r["question_id"],
                    "Topic": r.get("topic", ""),
                    "Latency (ms)": r.get("retrieval_latency_ms", 0.0),
                }
                for r in results
                if r.get("retrieval_latency_ms") is not None
            ]
        )
        if not lat_df.empty:
            chart_lat = (
                alt.Chart(lat_df)
                .mark_bar(color="#A855F7")
                .encode(
                    x=alt.X("Question ID:N", sort=None),
                    y=alt.Y("Latency (ms):Q"),
                    tooltip=["Question ID", "Topic", alt.Tooltip("Latency (ms):Q", format=".2f")],
                )
                .properties(height=260)
            )
            st.altair_chart(chart_lat, use_container_width=True)

    with ch4:
        st.markdown("#### Top-K Comparison (K = 1, 3, 5)")
        topk_comp = load_topk_comparison()
        if topk_comp and topk_comp.get("comparisons"):
            comp_df = pd.DataFrame(
                [
                    {
                        "Top-K": f"K={c['top_k']}",
                        "Hit-Rate": c["hit_rate"],
                        "MRR": c["mrr"],
                        "Avg Latency (ms)": c["avg_retrieval_latency_ms"],
                    }
                    for c in topk_comp["comparisons"]
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `--compare-top-k 1 3 5` to display Top-K comparison results.")

    # Faithfulness Charts Row 3
    st.markdown("#### Faithfulness, Claim Breakdown & Unanswerable Performance")
    if isinstance(fm, dict):
        f1, f2, f3 = st.columns(3)
        with f1:
            scores = [
                {"Question ID": r["question_id"], "Faithfulness": float(r["faithfulness_score"])}
                for r in results
                if r.get("answerable") is True and r.get("faithfulness_score") is not None
            ]
            if scores:
                f_df = pd.DataFrame(scores)
                chart_f = (
                    alt.Chart(f_df)
                    .mark_bar(color="#38BDF8")
                    .encode(
                        x=alt.X("Faithfulness:Q", bin=alt.Bin(maxbins=5)),
                        y="count():Q",
                    )
                    .properties(title="Faithfulness Score Distribution", height=230)
                )
                st.altair_chart(chart_f, use_container_width=True)
            else:
                st.info("No applicable faithfulness scores in this run.")

        with f2:
            claims_df = pd.DataFrame(
                [
                    {"Verdict": "Supported", "Claims": fm.get("total_supported_claims", 0)},
                    {"Verdict": "Unsupported", "Claims": fm.get("total_unsupported_claims", 0)},
                    {"Verdict": "Uncertain", "Claims": fm.get("total_uncertain_claims", 0)},
                ]
            )
            chart_c = (
                alt.Chart(claims_df)
                .mark_bar()
                .encode(
                    x="Verdict:N",
                    y="Claims:Q",
                    color=alt.Color(
                        "Verdict:N",
                        scale=alt.Scale(
                            domain=["Supported", "Unsupported", "Uncertain"],
                            range=["#22C55E", "#EF4444", "#F59E0B"],
                        ),
                    ),
                    tooltip=["Verdict", "Claims"],
                )
                .properties(title="Supported vs Unsupported Claims", height=230)
            )
            st.altair_chart(chart_c, use_container_width=True)

        with f3:
            unans = fm.get("unanswerable_metrics") or {}
            unans_df = pd.DataFrame(
                [
                    {"Metric": "Refusal Accuracy", "Rate": unans.get("refusal_accuracy") or 0.0},
                    {"Metric": "Unsupported Ans Rate", "Rate": unans.get("unsupported_answer_rate") or 0.0},
                    {"Metric": "Invented Source Rate", "Rate": unans.get("invented_sources_rate") or 0.0},
                ]
            )
            chart_u = (
                alt.Chart(unans_df)
                .mark_bar(color="#F97316")
                .encode(
                    x="Metric:N",
                    y=alt.Y("Rate:Q", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["Metric", alt.Tooltip("Rate:Q", format=".3f")],
                )
                .properties(title="Unanswerable Query Performance", height=230)
            )
            st.altair_chart(chart_u, use_container_width=True)
    else:
        unans_ret = rm.get("unanswerable_summary") or {}
        st.info(
            "Faithfulness score distribution and claim verdicts are **Not evaluated yet** "
            "(selected run was `retrieval`-only because `GEMINI_API_KEY` is not configured). "
            f"Unanswerable retrieval queries evaluated: `{unans_ret.get('count', 0)}` "
            f"(avg top similarity: `{unans_ret.get('avg_top_similarity_score')}`)."
        )

    # Filterable Results Table + CSV Download
    st.markdown("### Evaluation Results Table")
    topics = ["All"] + sorted({str(r.get("topic", "")) for r in results if r.get("topic")})
    diffs = ["All"] + sorted({str(r.get("difficulty", "")) for r in results if r.get("difficulty")})
    statuses = ["All", "Hit", "Miss", "Unanswerable", "Error"]

    flt1, flt2, flt3 = st.columns(3)
    topic_sel = flt1.selectbox("Filter by Topic", topics)
    diff_sel = flt2.selectbox("Filter by Difficulty", diffs)
    status_sel = flt3.selectbox("Filter by Status", statuses)

    filtered_rows = filter_evaluation_rows(
        results,
        topic_filter=topic_sel,
        difficulty_filter=diff_sel,
        status_filter=status_sel,
    )

    table_df = pd.DataFrame(
        [
            {
                "Question ID": r["question_id"],
                "Question": r["question"],
                "Topic": r.get("topic", ""),
                "Difficulty": r.get("difficulty", ""),
                "Expected Sources": ", ".join(r.get("expected_source_documents", [])),
                "Retrieved Sources": ", ".join(r.get("unique_retrieved_documents", [])),
                "Hit@K": r.get("hit_at_k") if r.get("hit_at_k") is not None else "N/A",
                "Faithfulness": (
                    r.get("faithfulness_score")
                    if r.get("faithfulness_score") is not None
                    else NOT_EVALUATED_TEXT
                ),
                "Latency (ms)": r.get("retrieval_latency_ms", ""),
                "Status": classify_evaluation_status(r),
            }
            for r in filtered_rows
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    csv_path = selected_json_path.with_suffix(".csv")
    if csv_path.exists():
        st.download_button(
            label="Download Full Evaluation Results (CSV)",
            data=csv_path.read_bytes(),
            file_name=csv_path.name,
            mime="text/csv",
        )


def render_dataset_explorer() -> None:
    """Render searchable and filterable view over the 24 collected ML documents."""
    st.subheader("Dataset Explorer")
    rows = load_dataset_explorer_rows()
    if not rows:
        st.error("`data/metadata.csv` not found or empty.")
        return

    all_topics: set[str] = set()
    for r in rows:
        for t in r["topic"].split(";"):
            if t.strip():
                all_topics.add(t.strip())

    c1, c2, c3 = st.columns([2, 1, 1])
    search_q = c1.text_input("Search filename, title, topic, or source")
    topic_sel = c2.selectbox("Filter by Topic", ["All"] + sorted(all_topics))
    fmt_sel = c3.selectbox("Filter by Format", ["All", "PDF", "TXT"])

    filtered = filter_dataset_rows(
        rows, search_query=search_q, topic_filter=topic_sel, format_filter=fmt_sel
    )
    st.caption(f"Showing {len(filtered)} of {len(rows)} educational documents.")

    df = pd.DataFrame(
        [
            {
                "Doc ID": r["doc_id"],
                "Filename": r["filename"],
                "Type": r["format"],
                "Topic": r["topic"],
                "Source URL": r["source_url"],
                "License": r["license"],
                "Status": r["processing_status"],
                "Words": r["word_count"],
                "Chunks": r["chunk_count"],
            }
            for r in filtered
        ]
    )
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Source URL": st.column_config.LinkColumn("Source URL"),
        },
    )


def render_about_project() -> None:
    """Render project objective, stack, metrics, limitations, and attribution."""
    st.subheader("About RAG Answer Quality Lab")
    st.markdown(
        f"""
        **UrSpayce AI Labs Project**

        ### Project Objective
        Build a transparent, reproducible Retrieval-Augmented Generation (RAG) question-answering system over 24 genuine Machine Learning educational documents (Stanford CS229 lecture notes, Google Machine Learning Crash Course guides, and Scikit-learn documentation) alongside an automated evaluation harness that measures **Retrieval Hit-Rate** and **Answer Faithfulness** separately.

        ### Technology Stack
        - **Python 3.11+ & PyMuPDF:** PDF and plain-text ingestion (`src/document_loader.py`)
        - **Deterministic Word Chunking:** 500-word chunks with 50-word overlap (`src/chunking.py`)
        - **Sentence Transformers (`{EMBEDDING_MODEL_NAME}`):** L2-normalized semantic embeddings (`src/embeddings.py`)
        - **FAISS (`IndexFlatIP`):** Fast cosine similarity vector retrieval (`src/vector_store.py`, `src/retriever.py`)
        - **Google Gen AI SDK (Gemini):** Context-grounded generation (`src/llm_client.py`, `src/rag_pipeline.py`) and claim-level faithfulness auditing (`evaluation/evaluate_faithfulness.py`)
        - **Pandas, Altair & Streamlit:** Interactive evaluation analytics and UI (`app/streamlit_app.py`)

        ### Evaluation Metric Definitions
        - **Retrieval Hit@K:** `1` if at least one `expected_source_documents` file appears in the top `K` retrieved chunks (`0` otherwise). Reported exclusively across the 50 answerable questions.
        - **Mean Reciprocal Rank (MRR):** Mean of `1 / rank` for the first relevant document per answerable query.
        - **Answer Faithfulness:** `Supported claims / (Supported claims + Unsupported claims + Uncertain claims)` verified solely against the retrieved context. Answers with zero factual claims (e.g., refusals) are marked Not Applicable.
        - **Unanswerable Refusal Accuracy:** Fraction of the 5 out-of-scope questions where the model refuses cleanly without fabricating facts or citing non-existent sources.

        ### Known Limitations
        1. Compact dense embeddings can miss exact mathematical derivations inside equation-heavy CS229 PDFs without hybrid keyword matching.
        2. Fixed 500-word chunking can split multi-paragraph explanations across boundaries.
        3. Live Gemini answer generation and LLM-based faithfulness scoring require a valid `GEMINI_API_KEY` configured in `.env`.
        """
    )


def main() -> None:
    """Launch the Streamlit multipage dashboard."""
    st.set_page_config(
        page_title="RAG Answer Quality Lab",
        page_icon="📊",
        layout="wide",
    )
    _inject_custom_styles()
    _render_header()

    st.sidebar.title("Navigation")
    selected_section = st.sidebar.radio(
        "Go to",
        NAV_SECTIONS,
        label_visibility="collapsed",
    )

    stats = load_overview_stats()
    gemini_ok, configured_model = is_gemini_configured()
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Vector Store:** {'Ready' if stats['vector_store_ready'] else 'Missing'} "
        f"({stats['total_vectors']} vectors)\n\n"
        f"**Gemini API:** {'Configured' if gemini_ok else 'Not configured'} (`{configured_model}`)\n\n"
        f"**Index Path:** `{FAISS_INDEX_PATH.name}` | **Results:** `{EVALUATION_RESULTS_DIR.name}/`"
    )

    if selected_section == "Project Overview":
        render_project_overview()
    elif selected_section == "Ask AI":
        render_ask_ai()
    elif selected_section == "Retrieval Explorer":
        render_retrieval_explorer()
    elif selected_section == "Evaluation Dashboard":
        render_evaluation_dashboard()
    elif selected_section == "Dataset Explorer":
        render_dataset_explorer()
    elif selected_section == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()
