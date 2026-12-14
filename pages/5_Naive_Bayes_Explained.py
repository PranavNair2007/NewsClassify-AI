"""Page 6: Naive Bayes Explained — Educational Guide, Worked Example & Interactive Calculator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.confidence import compute_worked_naive_bayes_example
from src.utils import apply_custom_styles, safe_set_page_config

safe_set_page_config(
    st,
    page_title="Naive Bayes Explained | NewsClassify AI",
    page_icon="🧮",
    layout="wide",
)

apply_custom_styles(st)

st.markdown(
    """
    <div class="newsroom-header">
        <h1>Multinomial Naive Bayes Explained</h1>
        <p>Intuition, Bayes' Theorem, Laplace Smoothing, and the Mandatory Step-by-Step Worked Calculation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Educational Theory Tabs
t1, t2, t3 = st.tabs(["1. Bayes' Theorem & Bag of Words", "2. Worked Example: 'Cricket team wins'", "3. Interactive Probability Calculator"])

with t1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Bayes' Theorem for Text Classification")
        st.latex(r"P(C \mid D) = \frac{P(D \mid C) \times P(C)}{P(D)}")
        st.markdown(
            """
            - **$C$**: News category (*Politics, Sports, Business, Entertainment*)
            - **$D$**: News document represented as a word-count vector
            - **$P(C \\mid D)$**: **Posterior probability** that document $D$ belongs to category $C$
            - **$P(D \\mid C)$**: **Likelihood** of observing document $D$'s words given category $C$
            - **$P(C)$**: **Prior probability** $= \\frac{\\text{Training articles in } C}{\\text{Total training articles}}$
            - **$P(D)$**: **Evidence** (constant across all classes for a given document)

            **Conditional Independence Assumption ("Naive"):**
            Given the category $C$, word occurrences are assumed conditionally independent:
            """
        )
        st.latex(r"P(D \mid C) \propto \prod_{i=1}^{n} P(w_i \mid C)^{f_i}")
        st.markdown(
            "Because multiplying many small probabilities causes floating-point **underflow**, "
            "Multinomial Naive Bayes computes sums in **log space**:"
        )
        st.latex(r"\log P(C) + \sum_{i=1}^{n} f_i \log P(w_i \mid C)")

    with c2:
        st.subheader("Bag of Words & Laplace Smoothing")
        bow_demo = pd.DataFrame(
            [
                {"Article": "Cricket team wins", "cricket": 1, "election": 0, "market": 0, "movie": 0},
                {"Article": "Election results announced", "cricket": 0, "election": 1, "market": 0, "movie": 0},
                {"Article": "Market prices increase", "cricket": 0, "election": 0, "market": 1, "movie": 0},
                {"Article": "Movie releases today", "cricket": 0, "election": 0, "market": 0, "movie": 1},
            ]
        )
        st.dataframe(bow_demo, width='stretch', hide_index=True)

        st.markdown("**Laplace (Additive) Smoothing Formula:**")
        st.latex(r"P(w \mid C) = \frac{\text{Count}(w, C) + \alpha}{\text{Total words in } C + \alpha \times |V|}")

        st.markdown(
            """
            <div class="formula-box">
                <strong>Zero-Frequency vs. Out-of-Vocabulary (OOV) Words:</strong><br>
                1. <strong>Word in vocabulary, absent from class $C$:</strong> Without smoothing ($\\alpha=0$), $P(w\\mid C)=0$ wipes out the entire product for class $C$. Laplace smoothing ($\\alpha > 0$) assigns a small non-zero probability.<br>
                2. <strong>Completely unknown OOV word (absent from entire training vocabulary):</strong> <code>CountVectorizer</code> ignores unknown tokens during transform; if too many tokens are unknown, NewsClassify AI's vocabulary-coverage check flags the article for editorial review.
            </div>
            """,
            unsafe_allow_html=True,
        )

with t2:
    st.info(
        "**Illustrative Worked Example (Separate from Trained BBC Model):** Demonstrates exact arithmetic "
        "for headline **\"Cricket team wins\"** comparing **Sports** vs. **Politics**."
    )

    default_res = compute_worked_naive_bayes_example()
    inp = default_res["inputs"]
    pri = default_res["priors"]
    sc = default_res["scores"]
    unsm = default_res["unsmoothed"]

    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.markdown("**Given Illustrative Corpus Counts**")
        st.markdown(
            f"""
            - Sports articles: **{inp['sports_docs']}** | Politics articles: **{inp['politics_docs']}** (Total = **{inp['total_docs']}**)
            - Vocabulary size $|V|$: **{inp['vocab_size']}**
            - Total Sports word occurrences: **{inp['total_sports_words']}**
            - Total Politics word occurrences: **{inp['total_politics_words']}**
            - Laplace smoothing $\\alpha$: **{inp['alpha']}**
            """
        )
        freq_df = pd.DataFrame(
            [
                {
                    "Word": w["word"],
                    "Sports Count": w["sports_count"],
                    "Politics Count": w["politics_count"],
                    "P(w | Sports)": f"{int(w['sports_numerator'])}/{int(w['sports_denominator'])} = {w['p_word_given_sports']:.6f}",
                    "P(w | Politics)": f"{int(w['politics_numerator'])}/{int(w['politics_denominator'])} = {w['p_word_given_politics']:.6f}",
                }
                for w in default_res["word_likelihoods"]
            ]
        )
        st.dataframe(freq_df, width='stretch', hide_index=True)

    with col_b:
        st.markdown("**Step-by-Step Arithmetic**")
        st.markdown(
            f"""
            1. **Prior Probabilities:**
               - $P(\\text{{Sports}}) = 60/100 = {pri['sports']:.1f}$
               - $P(\\text{{Politics}}) = 40/100 = {pri['politics']:.1f}$
            2. **Unnormalized Scores (with $\\alpha = 1$):**
               - $\\text{{Sports Score}} = 0.6 \\times \\frac{{21}}{{110}} \\times \\frac{{16}}{{110}} \\times \\frac{{11}}{{110}} = {sc['sports_unnormalized']:.10f}$
               - $\\text{{Politics Score}} = 0.4 \\times \\frac{{1}}{{90}} \\times \\frac{{3}}{{90}} \\times \\frac{{2}}{{90}} = {sc['politics_unnormalized']:.10f}$
            3. **Normalized Posterior Probabilities:**
               - $P(\\text{{Sports}} \\mid D) = \\mathbf{{{sc['sports_percentage']:.4f}\\%}}$
               - $P(\\text{{Politics}} \\mid D) = \\mathbf{{{sc['politics_percentage']:.4f}\\%}}$
            4. **What happens WITHOUT smoothing ($\\alpha = 0$)?**
               - Because `cricket` appears **0** times in Politics, $P(\\text{{cricket}} \\mid \\text{{Politics}}) = 0/80 = 0$, causing the unsmoothed Politics Score to collapse to **{unsm['politics_score']:.6f}**.
            """
        )
        st.success(f"Predicted Category: **{default_res['predicted_category']}** ({sc['sports_percentage']:.2f}%)")

with t3:
    st.subheader("Interactive Multinomial Naive Bayes Calculator")
    st.write("Adjust priors, word counts, vocabulary size, and Laplace smoothing (`alpha`) to observe live recalculation.")

    with st.form("nb_calculator_form"):
        c1, c2, c3, c4 = st.columns(4)
        s_docs = c1.number_input("Sports Articles", min_value=1, max_value=10000, value=60, step=1)
        p_docs = c2.number_input("Politics Articles", min_value=1, max_value=10000, value=40, step=1)
        v_size = c3.number_input("Vocabulary Size |V|", min_value=1, max_value=100000, value=10, step=1)
        alpha_val = c4.number_input("Laplace Alpha (α)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

        t_col1, t_col2 = st.columns(2)
        tot_s_words = t_col1.number_input("Total Sports Word Occurrences", min_value=1, max_value=1000000, value=100, step=5)
        tot_p_words = t_col2.number_input("Total Politics Word Occurrences", min_value=1, max_value=1000000, value=80, step=5)

        st.markdown("**Word Frequencies for Headline: `Cricket team wins`**")
        w1, w2, w3 = st.columns(3)
        c_crick_s = w1.number_input("cricket in Sports", min_value=0, max_value=10000, value=20)
        c_crick_p = w1.number_input("cricket in Politics", min_value=0, max_value=10000, value=0)
        c_team_s = w2.number_input("team in Sports", min_value=0, max_value=10000, value=15)
        c_team_p = w2.number_input("team in Politics", min_value=0, max_value=10000, value=2)
        c_wins_s = w3.number_input("wins in Sports", min_value=0, max_value=10000, value=10)
        c_wins_p = w3.number_input("wins in Politics", min_value=0, max_value=10000, value=1)

        calc_btn = st.form_submit_button("Recalculate Probabilities", type="primary")

    try:
        calc_res = compute_worked_naive_bayes_example(
            sports_docs=int(s_docs),
            politics_docs=int(p_docs),
            vocab_size=int(v_size),
            total_sports_words=int(tot_s_words),
            total_politics_words=int(tot_p_words),
            alpha=float(alpha_val),
            word_counts={
                "cricket": {"sports": int(c_crick_s), "politics": int(c_crick_p)},
                "team": {"sports": int(c_team_s), "politics": int(c_team_p)},
                "wins": {"sports": int(c_wins_s), "politics": int(c_wins_p)},
            },
        )
        cs = calc_res["scores"]
        r1, r2, r3 = st.columns(3)
        r1.metric("Sports Probability", f"{cs['sports_percentage']:.4f}%")
        r2.metric("Politics Probability", f"{cs['politics_percentage']:.4f}%")
        r3.metric("Predicted Class", calc_res["predicted_category"])

        if alpha_val == 0.0:
            st.warning("With alpha = 0 (no Laplace smoothing), any zero word count drives that category's score to 0!")

        calc_table = pd.DataFrame(
            [
                {
                    "Word": w["word"],
                    "P(w | Sports)": f"{w['sports_numerator']:.1f} / {w['sports_denominator']:.1f} = {w['p_word_given_sports']:.6f}",
                    "P(w | Politics)": f"{w['politics_numerator']:.1f} / {w['politics_denominator']:.1f} = {w['p_word_given_politics']:.6f}",
                }
                for w in calc_res["word_likelihoods"]
            ]
        )
        st.dataframe(calc_table, width='stretch', hide_index=True)
    except ValueError as err:
        st.error(f"Validation error: {err}")
