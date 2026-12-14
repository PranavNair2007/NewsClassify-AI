"""Page 9: About Project & Academic Case Study Documentation."""

from __future__ import annotations

import streamlit as st

from src.utils import METADATA_PATH, apply_custom_styles, load_json, safe_set_page_config

safe_set_page_config(
    st,
    page_title="About Project | NewsClassify AI",
    page_icon="ℹ️",
    layout="wide",
)

apply_custom_styles(st)
metadata = load_json(METADATA_PATH, default={})

st.markdown(
    """
    <div class="newsroom-header">
        <h1>About NewsClassify AI &mdash; Case Study No. 28</h1>
        <p>Multi-Class Multinomial Naive Bayes for Digital Newspaper Editorial Categorisation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1.3, 1])

with col1:
    st.subheader("Problem Statement & Objectives")
    st.markdown(
        """
        Digital newsrooms process hundreds of incoming breaking news dispatches daily across **Politics**,
        **Sports**, **Business**, and **Entertainment**. Manual routing creates editorial bottlenecks and
        inconsistent tagging. **NewsClassify AI** automates fast primary categorisation using **Bag of Words
        (`CountVectorizer`)** and **Multinomial Naive Bayes**, while safely forwarding low-confidence,
        overlapping, or out-of-vocabulary stories to human editors.

        **Key System Objectives:**
        - Automated single-article and bulk CSV classification in sub-millisecond inference time.
        - Explainable priors, word likelihoods, Laplace smoothing, and statistical token evidence.
        - Confidence-gated editorial workflow with SQLite persistence and controlled retraining.
        """
    )

    st.subheader("System Architecture Flow")
    st.code(
        "User -> Streamlit Interface -> Text Preprocessing -> CountVectorizer -> "
        "Multinomial Naive Bayes -> Probability Scores -> Confidence Decision -> "
        "Auto-Classification OR Editorial Review -> Verified Feedback DB",
        language="text",
    )

    st.subheader("Limitations & Scope Boundaries")
    st.markdown(
        """
        - **Single-Label Classifier:** Outputs probabilities across 4 mutually exclusive primary sections; overlapping stories are flagged for secondary tagging rather than true multi-label modeling.
        - **Probability Calibration:** Naive Bayes independence assumptions can overstate extreme probabilities on long articles.
        - **Domain Scope:** Trained on BBC News (2004–2005); vocabulary drift requires periodic controlled retraining on verified modern articles.
        - **Not a Fact Checker:** Categorises topical section only; does not verify truthfulness, misinformation, or political bias.
        """
    )

with col2:
    st.subheader("Student & Project Details (Editable)")
    if "student_info" not in st.session_state:
        st.session_state["student_info"] = {
            "name": "[Enter Name]",
            "roll": "[Enter Roll Number]",
            "course": "[Enter Course]",
            "college": "[Enter College Name]",
            "faculty": "[Enter Faculty Name]",
        }

    with st.form("student_details_form"):
        s_name = st.text_input("Student Name", value=st.session_state["student_info"]["name"])
        s_roll = st.text_input("Roll Number", value=st.session_state["student_info"]["roll"])
        s_course = st.text_input("Course", value=st.session_state["student_info"]["course"])
        s_college = st.text_input("College", value=st.session_state["student_info"]["college"])
        s_faculty = st.text_input("Faculty / Guide", value=st.session_state["student_info"]["faculty"])
        if st.form_submit_button("Update Details", type="primary"):
            st.session_state["student_info"] = {
                "name": s_name,
                "roll": s_roll,
                "course": s_course,
                "college": s_college,
                "faculty": s_faculty,
            }
            st.success("Student details updated for this session.")

    st.subheader("Technology Stack & Attribution")
    st.markdown(
        f"""
        - **Language & ML:** Python, Scikit-learn (`CountVectorizer`, `MultinomialNB`), Pandas, NumPy, Joblib
        - **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn, WordCloud
        - **Storage & Testing:** SQLite (parameterized SQL), Pytest
        - **Active Model Version:** `{metadata.get('model_version', 'v1.0.0')}`
        - **Dataset Attribution:** BBC News Full-Text Dataset by D. Greene & P. Cunningham (ICML 2006, UCD), `http://mlg.ucd.ie/datasets/bbc.html`. Copyright in original BBC news text remains with the BBC (academic research use).
        """
    )
