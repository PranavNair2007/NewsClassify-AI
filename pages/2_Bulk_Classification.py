"""Page 3: Bulk CSV Classification."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database import log_prediction
from src.predict import classify_batch, load_model_bundle
from src.utils import (
    CATEGORY_COLORS,
    SAMPLE_ARTICLES_PATH,
    apply_custom_styles,
    safe_set_page_config,
    format_category,
    get_or_create_session_id,
)

safe_set_page_config(
    st,
    page_title="Bulk Classification | NewsClassify AI",
    page_icon="📂",
    layout="wide",
)

apply_custom_styles(st)
session_id = get_or_create_session_id(st)


@st.cache_resource
def _get_model():
    return load_model_bundle()


st.markdown(
    """
    <div class="newsroom-header">
        <h1>Bulk News Article Classification</h1>
        <p>Upload a CSV batch of news headlines and articles to classify, flag editorial reviews, and export results.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Downloadable Sample CSV Template
with st.expander("Download Sample CSV Template & Format Guidelines", expanded=False):
    st.write(
        "Upload any UTF-8 CSV containing at least one text column (headline and/or article body). "
        "Download the template below to test batch processing immediately."
    )
    if SAMPLE_ARTICLES_PATH.exists():
        sample_bytes = SAMPLE_ARTICLES_PATH.read_bytes()
        st.download_button(
            label="Download Sample CSV Template (sample_articles.csv)",
            data=sample_bytes,
            file_name="sample_articles_template.csv",
            mime="text/csv",
        )
    else:
        fallback_csv = "title,text\nParliament approves fiscal bill,Lawmakers voted on tax changes.\n"
        st.download_button(
            label="Download Sample CSV Template",
            data=fallback_csv.encode("utf-8"),
            file_name="sample_articles_template.csv",
            mime="text/csv",
        )

uploaded = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded is not None:
    try:
        if uploaded.size == 0:
            st.error("Uploaded CSV file is empty (0 bytes). Please upload a valid CSV with headers and rows.")
            st.stop()
        df_input = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse CSV file: {exc}")
        st.stop()

    if df_input.empty or len(df_input.columns) == 0:
        st.error("CSV contains no rows or columns to classify.")
        st.stop()

    st.success(f"Loaded `{uploaded.name}` with **{len(df_input):,}** rows and **{len(df_input.columns)}** columns.")
    with st.expander("Preview Uploaded Data (Top 5 Rows)", expanded=False):
        st.dataframe(df_input.head(5), width='stretch')

    cols = list(df_input.columns)
    none_option = "— None —"
    col_options = [none_option] + cols

    default_title_idx = next((i + 1 for i, c in enumerate(cols) if c.lower() in {"title", "headline"}), 0)
    default_text_idx = next((i + 1 for i, c in enumerate(cols) if c.lower() in {"text", "article", "content", "body"}), 0)

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        title_col_sel = st.selectbox("Select Headline Column (optional)", col_options, index=default_title_idx)
    with c2:
        text_col_sel = st.selectbox("Select Article Content Column (optional)", col_options, index=default_text_idx)
    with c3:
        save_to_db = st.checkbox("Log results to Newsroom DB & Review Queue", value=True)

    title_col = None if title_col_sel == none_option else title_col_sel
    text_col = None if text_col_sel == none_option else text_col_sel

    if title_col is None and text_col is None:
        st.warning("Please select at least one Headline or Article Content column before running batch classification.")
    else:
        if st.button("Run Batch Classification", type="primary"):
            pipeline, metadata = _get_model()
            progress_bar = st.progress(0.0, text="Starting batch classification...")

            def _on_progress(done: int, total: int) -> None:
                progress_bar.progress(done / total, text=f"Classified {done} of {total} articles...")

            results_df = classify_batch(
                df_input,
                title_col=title_col,
                text_col=text_col,
                pipeline=pipeline,
                metadata=metadata,
                progress_callback=_on_progress,
            )

            if save_to_db:
                for idx, row in df_input.iterrows():
                    h_val = "" if not title_col or pd.isna(row[title_col]) else str(row[title_col]).strip()
                    t_val = "" if not text_col or pd.isna(row[text_col]) else str(row[text_col]).strip()
                    if h_val or t_val:
                        from src.predict import classify_article
                        single_res = classify_article(h_val, t_val, pipeline=pipeline, metadata=metadata)
                        log_prediction(single_res, h_val, t_val, session_id=session_id)

            progress_bar.empty()
            st.session_state["bulk_results_df"] = results_df
            st.session_state["bulk_source_df"] = df_input

if "bulk_results_df" in st.session_state:
    res_df = st.session_state["bulk_results_df"].copy()
    res_df["Predicted Section"] = res_df["predicted_category"].apply(format_category)

    total_rows = len(res_df)
    flagged_count = int(res_df["needs_review"].sum())
    auto_count = total_rows - flagged_count
    avg_conf = float(res_df["confidence_pct"].mean()) if total_rows else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Articles", total_rows)
    k2.metric("Auto-Categorised", auto_count)
    k3.metric("Editorial Review Flagged", flagged_count)
    k4.metric("Mean Confidence", f"{avg_conf:.1f}%")

    ch_col, tbl_col = st.columns([1, 1.8])
    with ch_col:
        counts_df = res_df["Predicted Section"].value_counts().reset_index()
        counts_df.columns = ["Section", "Articles"]
        fig = px.bar(
            counts_df,
            x="Section",
            y="Articles",
            color="Section",
            color_discrete_map={format_category(k): v for k, v in CATEGORY_COLORS.items()},
            title="Batch Classification Distribution",
        )
        fig.update_layout(showlegend=False, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=360)
        st.plotly_chart(fig, width='stretch')

    with tbl_col:
        st.subheader("Batch Results")
        st.dataframe(
            res_df[
                [
                    "row_number",
                    "headline",
                    "Predicted Section",
                    "confidence_pct",
                    "second_category",
                    "vocab_coverage_pct",
                    "decision_status",
                    "needs_review",
                    "review_reason",
                ]
            ],
            width='stretch',
            hide_index=True,
        )

    csv_bytes = res_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Classification Results CSV",
        data=csv_bytes,
        file_name="newsclassify_bulk_results.csv",
        mime="text/csv",
        type="primary",
    )
