"""Page 2: Single News Article Classification."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.database import log_prediction
from src.predict import classify_article, load_model_bundle
from src.utils import (
    CATEGORY_COLORS,
    TARGET_CATEGORIES,
    apply_custom_styles,
    safe_set_page_config,
    category_badge_html,
    format_category,
    get_or_create_session_id,
)

safe_set_page_config(
    st,
    page_title="Classify News | NewsClassify AI",
    page_icon="📝",
    layout="wide",
)

apply_custom_styles(st)
session_id = get_or_create_session_id(st)


@st.cache_resource
def _get_model():
    return load_model_bundle()


SAMPLE_ARTICLES = {
    "— Select a sample article —": {"headline": "", "text": ""},
    "[Politics] Parliamentary Budget & Electoral Reform Debate": {
        "headline": "Prime Minister outlines tax bill and electoral reform ahead of parliamentary vote",
        "text": (
            "Cabinet ministers met opposition leaders in Westminster on Wednesday to debate the government's "
            "proposed budget legislation and local election reforms. Senior MPs argued over public spending "
            "targets, healthcare funding, and coalition policy pledges ahead of next month's general election."
        ),
    },
    "[Sports] National Cricket Victory in Championship Final": {
        "headline": "India seals thrilling cricket championship win after unbeaten captain knock",
        "text": (
            "The national cricket team chased down 284 runs in the final over to lift the championship trophy. "
            "Fast bowlers claimed four early wickets before the skipper struck twelve boundaries in an unbeaten "
            "century at the packed stadium, earning praise from the coach and tournament selectors."
        ),
    },
    "[Business] Central Bank Policy & Quarterly Corporate Earnings": {
        "headline": "Stock markets climb as banking profits beat quarterly investor forecasts",
        "text": (
            "London and European equity indices rose sharply after major banks and retail firms posted stronger "
            "than expected quarterly revenues. Economists noted that steady interest rates, resilient consumer "
            "spending, and merger talks lifted corporate shares and export growth expectations."
        ),
    },
    "[Entertainment] International Film Festival Awards & Box Office": {
        "headline": "Acclaimed director's musical drama sweeps film awards and tops weekend box office",
        "text": (
            "The star-studded cinema release claimed best picture, best actress, and best original score at "
            "Sunday's awards ceremony. Theater chains reported record ticket sales worldwide as audiences praised "
            "the screenplay, soundtrack album, and lead cast performances."
        ),
    },
    "[Ambiguous: Politics + Business] Corporate Tax Increase on Multinationals": {
        "headline": "Government increases taxes on large companies",
        "text": (
            "The finance minister introduced new parliamentary legislation raising corporate tax rates on "
            "multinational corporations and energy firms while announcing treasury incentives for domestic "
            "shareholders and small business investment."
        ),
    },
    "[Ambiguous: Entertainment + Business] Actor Launches New Business Venture": {
        "headline": "Famous actor launches a new business venture",
        "text": (
            "The award-winning film star unveiled a commercial consumer brand backed by private equity investors, "
            "combining movie studio merchandising with global retail distribution and quarterly revenue targets."
        ),
    },
    "[Ambiguous: Sports + Entertainment] Cricket Player in Feature Film": {
        "headline": "Cricket player appears in a Bollywood movie",
        "text": (
            "The star national team bowler makes a cameo appearance alongside leading cinema actors in an upcoming "
            "musical drama whose trailer and soundtrack premiered ahead of the tournament season."
        ),
    },
    "[Ambiguous: Politics + Sports] Government Funding for National Sports": {
        "headline": "Government announces funding for national sports programmes",
        "text": (
            "The sports minister and parliament approved a multi-year public budget allocation to upgrade "
            "Olympic training stadiums, youth athletics academies, and national team coaching facilities."
        ),
    },
}


st.markdown(
    """
    <div class="newsroom-header">
        <h1>Classify News Article</h1>
        <p>Submit a headline and article body for instant Multinomial Naive Bayes categorisation and editorial confidence triage.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "classify_headline" not in st.session_state:
    st.session_state["classify_headline"] = ""
if "classify_text" not in st.session_state:
    st.session_state["classify_text"] = ""

sample_choice = st.selectbox("Load Sample News Article (includes 4 single-section and 4 overlapping cases):", list(SAMPLE_ARTICLES.keys()))
if sample_choice != "— Select a sample article —":
    if st.session_state.get("_last_sample_choice") != sample_choice:
        st.session_state["classify_headline"] = SAMPLE_ARTICLES[sample_choice]["headline"]
        st.session_state["classify_text"] = SAMPLE_ARTICLES[sample_choice]["text"]
        st.session_state["_last_sample_choice"] = sample_choice

with st.form("classify_article_form"):
    headline_input = st.text_input(
        "Article Headline",
        key="classify_headline",
        placeholder="e.g., Parliament debates new economic tax reform bill",
    )
    article_input = st.text_area(
        "Article Content",
        key="classify_text",
        height=180,
        placeholder="Paste the full news article body here (or enter just a headline above)...",
    )
    b1, b2, _ = st.columns([1.2, 1, 3.8])
    submit_btn = b1.form_submit_button("Classify Article", type="primary", width='stretch')
    clear_btn = b2.form_submit_button("Clear", width='stretch')

if clear_btn:
    st.session_state["classify_headline"] = ""
    st.session_state["classify_text"] = ""
    st.session_state["_last_sample_choice"] = "— Select a sample article —"
    st.session_state.pop("last_classification_result", None)
    st.rerun()

if submit_btn:
    h_clean = headline_input.strip()
    t_clean = article_input.strip()
    if not h_clean and not t_clean:
        st.error("Input validation error: Please enter a headline, article content, or both before classifying.")
    elif len(h_clean) + len(t_clean) < 3:
        st.error("Input validation error: Input is too short to classify reliably.")
    else:
        with st.spinner("Running preprocessing, CountVectorizer feature extraction, and Naive Bayes inference..."):
            pipeline, metadata = _get_model()
            res = classify_article(h_clean, t_clean, pipeline=pipeline, metadata=metadata)
            pred_id = log_prediction(res, h_clean, t_clean, session_id=session_id)
            res["db_id"] = pred_id
            st.session_state["last_classification_result"] = res

if "last_classification_result" in st.session_state:
    res = st.session_state["last_classification_result"]
    pred_cat = res["predicted_category"]
    conf_pct = res["confidence"] * 100.0
    sec_cat = res["second_category"]
    sec_pct = res["second_confidence"] * 100.0
    status = res["decision_status"]

    if status == "auto_categorised":
        banner_cls = "status-auto"
    elif status == "editorial_review":
        banner_cls = "status-review"
    else:
        banner_cls = "status-uncertain"

    st.markdown(
        f"""
        <div class="status-banner {banner_cls}">
            <strong>{res['decision_label']}</strong><br>
            {res['review_reason']}
            {" &bull; <em>Logged to Editorial Review queue (ID #" + str(res['db_id']) + ").</em>" if res['needs_review'] else " &bull; <em>Recorded in Prediction History (ID #" + str(res['db_id']) + ").</em>"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Primary Prediction</div>
                <div style="margin-top:0.35rem;">{category_badge_html(pred_cat)}</div>
                <div class="metric-sub">Single-label multi-class output</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Model Confidence Score</div>
                <div class="metric-value">{conf_pct:.2f}%</div>
                <div class="metric-sub">Runner-up: {format_category(sec_cat)} ({sec_pct:.2f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Vocabulary Coverage</div>
                <div class="metric-value">{res['vocab_coverage']*100:.1f}%</div>
                <div class="metric-sub">{res['recognized_tokens']} / {res['total_tokens']} clean tokens recognized</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Prediction Latency</div>
                <div class="metric-value">{res['latency_ms']:.2f} ms</div>
                <div class="metric-sub">Model {res['model_version']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart, col_ev = st.columns([1.2, 1])
    with col_chart:
        st.subheader("Category Probability Distribution")
        probs = res["probabilities"]
        ordered_cats = sorted(probs.keys(), key=lambda c: probs[c], reverse=True)
        fig = go.Figure(
            go.Bar(
                x=[probs[c] * 100 for c in ordered_cats],
                y=[format_category(c) for c in ordered_cats],
                orientation="h",
                marker_color=[CATEGORY_COLORS.get(c, "#3B82F6") for c in ordered_cats],
                text=[f"{probs[c]*100:.2f}%" for c in ordered_cats],
                textposition="outside",
            )
        )
        fig.update_layout(
            xaxis=dict(title="Probability Score (%)", range=[0, 112]),
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#0F172A"),
            height=300,
            margin=dict(t=20, b=40, l=100, r=30),
        )
        st.plotly_chart(fig, width='stretch')
        st.caption(
            "Note: Multinomial Naive Bayes assumes conditional word independence; probability scores indicate "
            "relative model support across the four sections rather than calibrated real-world guarantees."
        )

    with col_ev:
        st.subheader("Model Token Evidence (Log-Likelihood Lift)")
        if res["supporting_tokens"]:
            ev_df = pd.DataFrame(res["supporting_tokens"]).rename(
                columns={
                    "token": "Recognized Word",
                    "count_in_article": "Count in Input",
                    "log_likelihood_lift": "Log-Odds Lift",
                }
            )
            st.dataframe(ev_df, width='stretch', hide_index=True)
            st.caption(
                "Statistical evidence only: shows words whose training-corpus log-likelihood is higher in "
                f"**{format_category(pred_cat)}** than in the other three categories (not a causal explanation)."
            )
        else:
            st.warning(
                "No recognized vocabulary tokens were found in this input. Out-of-vocabulary or non-lexical inputs "
                "cannot be reliably classified and are automatically flagged for editorial review."
            )

        if res["sample_unknown_tokens"]:
            st.caption(f"Unseen / ignored out-of-vocabulary tokens (sample): `{', '.join(res['sample_unknown_tokens'])}`")
