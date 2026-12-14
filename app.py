"""NewsClassify AI — Application Entrypoint & Home Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.database import get_dashboard_counts, get_predictions, init_db
from src.eda import EDA_SUMMARY_PATH, plotly_category_distribution
from src.utils import (
    METADATA_PATH,
    METRICS_PATH,
    apply_custom_styles,
    format_category,
    get_or_create_session_id,
    load_json,
    safe_set_page_config,
)

safe_set_page_config(
    st,
    page_title="NewsClassify AI | Newsroom Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=300)
def _load_static_artifacts():
    metadata = load_json(METADATA_PATH, default={})
    metrics = load_json(METRICS_PATH, default={})
    eda_summary = load_json(EDA_SUMMARY_PATH, default={})
    return metadata, metrics, eda_summary


def render_home_dashboard() -> None:
    """Render the Home Dashboard page."""
    apply_custom_styles(st)
    init_db()
    session_id = get_or_create_session_id(st)
    metadata, metrics, eda_summary = _load_static_artifacts()

    # Header Banner
    st.markdown(
        """
        <div class="newsroom-header">
            <h1>NewsClassify AI &mdash; Intelligent News Article Categoriser</h1>
            <p>Intelligent News Categorisation for Modern Newsrooms &bull; Case Study No. 28 (Multinomial Naive Bayes)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar workspace controls
    with st.sidebar:
        st.markdown("### Workspace Mode")
        isolate_session = st.toggle(
            "Isolate my browser session",
            value=False,
            help="Filter prediction history and counts to this browser tab's session ID.",
        )
        active_session = session_id if isolate_session else None
        st.caption(f"Session ID: `{session_id}`")
        st.caption(f"Active Model: `{metadata.get('model_version', 'N/A')}`")

    counts = get_dashboard_counts(session_id=active_session)
    total_dataset = eda_summary.get("total_articles", metadata.get("split_sizes", {}).get("total", 0))
    num_cats = eda_summary.get("num_categories", 4)
    test_acc = metrics.get("accuracy", 0.0)
    macro_f1 = metrics.get("macro_f1", 0.0)

    # KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, "Dataset Articles", f"{total_dataset:,}", "Cleaned BBC 4-section corpus"),
        (c2, "News Categories", f"{num_cats}", "Politics, Sports, Business, Ent."),
        (c3, "Test Accuracy", f"{test_acc * 100:.2f}%", f"{metrics.get('test_samples', 0)} test articles"),
        (c4, "Macro F1-Score", f"{macro_f1 * 100:.2f}%", "Balanced across all 4 sections"),
        (c5, "Classified Articles", f"{counts['total_classified']:,}", "Logged in newsroom DB"),
        (c6, "Awaiting Review", f"{counts['pending_review']:,}", "Flagged for human editor"),
    ]

    for col, label, val, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{val}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Main Two-Column Overview
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        st.subheader("Dataset Section Distribution")
        if eda_summary and "category_counts" in eda_summary:
            fig = plotly_category_distribution(eda_summary)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("EDA summary not found. Run `python -m src.eda` to generate dataset statistics.")

    with right_col:
        st.subheader("Newsroom Quick Actions")
        st.markdown(
            """
            <div class="content-card">
                <strong>Automated Editorial Triage</strong><br>
                NewsClassify AI uses a trained <strong>CountVectorizer + Multinomial Naive Bayes</strong> pipeline
                to route breaking news into <em>Politics</em>, <em>Sports</em>, <em>Business</em>, or <em>Entertainment</em>
                in milliseconds. Articles with low confidence, narrow top-two margins, or unrecognized vocabulary are
                automatically routed to the Editorial Review queue.
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav1, nav2 = st.columns(2)
        with nav1:
            st.page_link("pages/1_Classify_News.py", label="Classify Single Article", icon="📝", width="stretch")
            st.page_link("pages/3_Dataset_EDA.py", label="Explore Dataset & EDA", icon="📊", width="stretch")
            st.page_link("pages/5_Naive_Bayes_Explained.py", label="Naive Bayes Math", icon="🧮", width="stretch")
        with nav2:
            st.page_link("pages/2_Bulk_Classification.py", label="Bulk CSV Classification", icon="📂", width="stretch")
            st.page_link("pages/4_Model_Performance.py", label="Model Evaluation", icon="📈", width="stretch")
            st.page_link("pages/6_Editorial_Review.py", label="Editorial Review Queue", icon="✅", width="stretch")

        hp = metadata.get("hyperparameters", {})
        vocab_sz = hp.get("vocabulary_size")
        vocab_str = f"{vocab_sz:,}" if isinstance(vocab_sz, int) else str(vocab_sz or "N/A")
        thresh = metadata.get("confidence_thresholds", {})

        st.markdown(
            f"""
            <div class="content-card">
                <strong>Active Pipeline Configuration</strong><br>
                &bull; Smoothing: <code>alpha = {hp.get('alpha', 'N/A')}</code><br>
                &bull; Vocabulary Size: <code>{vocab_str}</code> terms<br>
                &bull; Auto-Categorise Threshold: <code>{thresh.get('auto_threshold', 0.80) * 100:.0f}%</code><br>
                &bull; Overlap Margin Threshold: <code>{thresh.get('margin_threshold', 0.15) * 100:.0f} pp</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # Recent Classification Activity
    st.subheader("Recent Newsroom Classification Activity")
    recent = get_predictions(session_id=active_session, limit=8)
    if recent:
        recent_df = pd.DataFrame(
            [
                {
                    "Article ID": r["article_uid"],
                    "Headline": r["headline"][:75] + ("..." if len(r["headline"]) > 75 else ""),
                    "Predicted": format_category(r["predicted_category"]),
                    "Confidence": f"{r['confidence'] * 100:.1f}%",
                    "Final Section": format_category(r["final_category"]) if r["final_category"] else "Pending",
                    "Status": r["review_status"].replace("_", " ").title(),
                    "Timestamp": r["created_at"],
                }
                for r in recent
            ]
        )
        st.dataframe(recent_df, width="stretch", hide_index=True)
    else:
        st.info(
            "No live articles classified yet. Open **Classify News** or **Bulk Classification** from the sidebar to categorize articles."
        )

    st.caption(
        "Note: This local demonstration stores classifications and editorial reviews in SQLite (`database/newsroom.db`). "
        "For confidential or production newsrooms, connect an authenticated persistent database."
    )


pages = [
    st.Page(render_home_dashboard, title="Home Dashboard", icon="🏠", default=True),
    st.Page("pages/1_Classify_News.py", title="Classify News", icon="📝"),
    st.Page("pages/2_Bulk_Classification.py", title="Bulk Classification", icon="📂"),
    st.Page("pages/3_Dataset_EDA.py", title="Dataset & EDA", icon="📊"),
    st.Page("pages/4_Model_Performance.py", title="Model Performance", icon="📈"),
    st.Page("pages/5_Naive_Bayes_Explained.py", title="Naive Bayes Explained", icon="🧮"),
    st.Page("pages/6_Editorial_Review.py", title="Editorial Review", icon="✅"),
    st.Page("pages/7_Prediction_History.py", title="Prediction History", icon="🗂️"),
    st.Page("pages/8_About_Project.py", title="About Project", icon="ℹ️"),
]

pg = st.navigation(pages)
pg.run()
