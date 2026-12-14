"""Page 4: Dataset and Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from src.eda import (
    EDA_SUMMARY_PATH,
    plotly_avg_word_count_by_category,
    plotly_category_distribution,
    plotly_top_words,
    plotly_word_count_distribution,
    prepare_article_metrics_df,
)
from src.utils import (
    CATEGORY_COLORS,
    CHARTS_DIR,
    CLEANED_DATA_PATH,
    TARGET_CATEGORIES,
    apply_custom_styles,
    safe_set_page_config,
    format_category,
    load_json,
)

safe_set_page_config(
    st,
    page_title="Dataset & EDA | NewsClassify AI",
    page_icon="📊",
    layout="wide",
)

apply_custom_styles(st)


@st.cache_data(ttl=300)
def _load_eda_data():
    summary = load_json(EDA_SUMMARY_PATH, default={})
    df = pd.read_csv(CLEANED_DATA_PATH) if CLEANED_DATA_PATH.exists() else pd.DataFrame()
    metrics_df = prepare_article_metrics_df(df) if not df.empty else pd.DataFrame()
    return summary, df, metrics_df


summary, df_clean, metrics_df = _load_eda_data()

st.markdown(
    """
    <div class="newsroom-header">
        <h1>Dataset &amp; Exploratory Data Analysis (EDA)</h1>
        <p>Corpus composition, cleaning audit, article length patterns, and category-wise vocabulary analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

ds_stats = summary.get("dataset_cleaning_stats", {})

# Source & Attribution Card
st.markdown(
    f"""
    <div class="content-card">
        <strong>Dataset Source &amp; Licence Attribution</strong><br>
        &bull; <strong>Source:</strong> {ds_stats.get('dataset_source', 'BBC News Full-Text Dataset (D. Greene & P. Cunningham, UCD / ICML 2006)')}<br>
        &bull; <strong>Reference URL:</strong> <code>http://mlg.ucd.ie/datasets/bbc.html</code><br>
        &bull; <strong>Scope Selection:</strong> Original corpus contains <strong>{ds_stats.get('raw_total_articles', 2225):,}</strong> articles across 5 sections;
          <strong>{ds_stats.get('excluded_other_categories', 401)}</strong> <em>Technology</em> articles were excluded per Case Study No. 28 requirements.<br>
        &bull; <strong>Copyright &amp; Redistribution Notice:</strong> Original BBC article text copyright is owned by the BBC for non-commercial academic research.
          Raw text redistribution is restricted; run <code>python -m src.download_data</code> locally to fetch the official archive.
    </div>
    """,
    unsafe_allow_html=True,
)

# Summary KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Cleaned Articles", f"{summary.get('total_articles', 0):,}")
k2.metric("Missing / Invalid Removed", f"{ds_stats.get('removed_missing_or_invalid', 0)}")
k3.metric(
    "Duplicates Removed",
    f"{ds_stats.get('removed_exact_duplicates', 0) + ds_stats.get('removed_near_duplicates', 0)}",
    delta=f"{ds_stats.get('removed_exact_duplicates', 0)} exact, {ds_stats.get('removed_near_duplicates', 0)} near",
    delta_color="off",
)
k4.metric("Raw Vocab Size", f"{summary.get('raw_vocabulary_size', 0):,}")
k5.metric("Clean Vocab Size", f"{summary.get('clean_vocabulary_size', 0):,}")

st.divider()

# Distribution & Balance Analysis
col1, col2 = st.columns([1.25, 1])
with col1:
    if summary:
        st.plotly_chart(plotly_category_distribution(summary), width='stretch')
with col2:
    st.subheader("Class Balance Assessment")
    ratio = summary.get("imbalance_ratio", 1.0)
    st.markdown(
        f"""
        <div class="content-card">
            <strong>Max-to-Min Category Ratio:</strong> <code>{ratio}:1</code><br><br>
            The 4 target categories range from <strong>{summary.get('category_counts', {}).get('entertainment', 0)}</strong>
            (Entertainment, {summary.get('category_percentages', {}).get('entertainment', 0):.1f}%) to
            <strong>{summary.get('category_counts', {}).get('business', 0)}</strong>
            (Business, {summary.get('category_percentages', {}).get('business', 0):.1f}%).<br><br>
            Because the imbalance ratio is modest (&lt; 1.5:1) and every class has hundreds of articles,
            <strong>synthetic oversampling (e.g., SMOTE) is neither necessary nor recommended</strong>: applying SMOTE
            to sparse bag-of-words count vectors creates fractional non-integer pseudo-counts that violate Multinomial
            Naive Bayes count assumptions and risks distorting genuine word priors. Stratified splitting and macro F1
            evaluation handle this mild variation cleanly.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Length Analysis
st.subheader("Article Length & Word Count Analysis")
lc1, lc2 = st.columns(2)
with lc1:
    if not metrics_df.empty:
        st.plotly_chart(plotly_word_count_distribution(metrics_df), width='stretch')
with lc2:
    if summary:
        st.plotly_chart(plotly_avg_word_count_by_category(summary), width='stretch')

# Vocabulary Analysis
st.subheader("Vocabulary & Top Words Analysis")
vc1, vc2 = st.columns(2)
with vc1:
    if summary and "top_20_overall_words" in summary:
        st.plotly_chart(
            plotly_top_words(summary["top_20_overall_words"][:15], "Top 15 Words Overall (After Stop-Word Removal)"),
            width='stretch',
        )
with vc2:
    cat_choice = st.selectbox(
        "Inspect Top 15 Words for Category",
        TARGET_CATEGORIES,
        format_func=format_category,
    )
    if summary and "category_stats" in summary:
        cat_top = summary["category_stats"][cat_choice]["top_15_words"]
        st.plotly_chart(
            plotly_top_words(
                cat_top,
                f"Top 15 Preprocessed Words — {format_category(cat_choice)}",
                color=CATEGORY_COLORS[cat_choice],
            ),
            width='stretch',
        )

# Word Clouds
wc_img = CHARTS_DIR / "category_wordclouds.png"
if wc_img.exists():
    with st.expander("Category Word Clouds (Generated from Cleaned Corpus)", expanded=False):
        st.image(str(wc_img), width='stretch')

# Interactive Dataset Preview & Filters
st.subheader("Interactive Dataset Explorer")
if not metrics_df.empty:
    f1, f2, f3 = st.columns([1, 1, 1.5])
    with f1:
        cat_filter = st.multiselect(
            "Filter Categories",
            options=TARGET_CATEGORIES,
            default=TARGET_CATEGORIES,
            format_func=format_category,
        )
    with f2:
        min_words = st.slider("Minimum Raw Word Count", 0, int(metrics_df["raw_word_count"].max()), 0)
    with f3:
        keyword_filter = st.text_input("Search Headline / Text Keyword", placeholder="e.g., election, cricket, profit")

    filtered = metrics_df[
        metrics_df["category"].isin(cat_filter) & (metrics_df["raw_word_count"] >= min_words)
    ].copy()
    if keyword_filter.strip():
        kw = keyword_filter.strip().lower()
        filtered = filtered[
            filtered["title"].str.lower().str.contains(kw, na=False)
            | filtered["text"].str.lower().str.contains(kw, na=False)
        ]

    st.caption(f"Showing top 50 of **{len(filtered):,}** matching articles.")
    preview = filtered[["article_id", "category_label", "title", "raw_word_count", "clean_word_count"]].head(50)
    preview = preview.rename(
        columns={
            "article_id": "ID",
            "category_label": "Category",
            "title": "Headline",
            "raw_word_count": "Raw Words",
            "clean_word_count": "Clean Words",
        }
    )
    st.dataframe(preview, width='stretch', hide_index=True)
else:
    st.info("Full cleaned dataset CSV is not stored locally; showing aggregated EDA statistics only.")

# Download EDA Summary (Respecting BBC Copyright on full text)
st.download_button(
    label="Download EDA Summary Statistics (JSON)",
    data=json.dumps(summary, indent=2).encode("utf-8"),
    file_name="newsclassify_eda_summary.json",
    mime="application/json",
)
