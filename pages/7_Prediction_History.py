"""Page 8: Prediction History & Audit Log."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.database import get_predictions, init_db
from src.utils import (
    TARGET_CATEGORIES,
    apply_custom_styles,
    safe_set_page_config,
    format_category,
    get_or_create_session_id,
)

safe_set_page_config(
    st,
    page_title="Prediction History | NewsClassify AI",
    page_icon="🗂️",
    layout="wide",
)

apply_custom_styles(st)
init_db()
session_id = get_or_create_session_id(st)

st.markdown(
    """
    <div class="newsroom-header">
        <h1>Classification Prediction History</h1>
        <p>Search, filter, audit, and export logged news article classifications and editorial decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "**Privacy & Deployment Notice:** In a shared public cloud demo, a single SQLite file may be shared across concurrent "
    "visitors unless session isolation is enabled below. Do **not** submit confidential or embargoed newsroom drafts to a "
    "public demo instance; for production newsrooms, deploy behind authentication with an isolated persistent database."
)

f1, f2, f3, f4 = st.columns([1.6, 1, 1, 1])
with f1:
    search_q = st.text_input("Search by Headline, Text, or Article ID", placeholder="Search keywords...")
with f2:
    cat_filter = st.selectbox(
        "Category Filter",
        options=["all"] + TARGET_CATEGORIES,
        format_func=lambda x: "All Categories" if x == "all" else format_category(x),
    )
with f3:
    status_filter = st.selectbox(
        "Status Filter",
        options=["all", "auto_accepted", "pending_review", "approved", "corrected"],
        format_func=lambda x: "All Statuses" if x == "all" else x.replace("_", " ").title(),
    )
with f4:
    isolate = st.checkbox("My session only", value=False, help=f"Session ID: {session_id}")

rows = get_predictions(
    session_id=session_id if isolate else None,
    review_status=status_filter,
    category=cat_filter,
    search_query=search_q,
    limit=500,
)

if rows:
    hist_df = pd.DataFrame(
        [
            {
                "Article ID": r["article_uid"],
                "Headline": r["headline"],
                "Predicted Category": format_category(r["predicted_category"]),
                "Confidence (%)": round(r["confidence"] * 100.0, 2),
                "Final Editorial Category": format_category(r["final_category"]) if r["final_category"] else "Pending",
                "Secondary Category": format_category(r["secondary_category"]) if r.get("secondary_category") else "-",
                "Classification Date": r["created_at"],
                "Review Status": r["review_status"].replace("_", " ").title(),
                "Model Version": r["model_version"],
            }
            for r in rows
        ]
    )

    st.metric("Matching Classification Records", len(hist_df))
    st.dataframe(hist_df, width='stretch', hide_index=True)

    csv_data = hist_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Filtered History as CSV",
        data=csv_data,
        file_name="newsclassify_prediction_history.csv",
        mime="text/csv",
        type="primary",
    )
else:
    st.warning("No classification records match the active filters.")
