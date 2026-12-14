"""Page 7: Editorial Review Queue & Verified Feedback Workflow."""

from __future__ import annotations

import json
import streamlit as st

from src.database import (
    get_predictions,
    get_verified_feedback,
    init_db,
    submit_editorial_review,
)
from src.utils import (
    TARGET_CATEGORIES,
    apply_custom_styles,
    safe_set_page_config,
    category_badge_html,
    format_category,
    get_or_create_session_id,
)

safe_set_page_config(
    st,
    page_title="Editorial Review | NewsClassify AI",
    page_icon="✅",
    layout="wide",
)

apply_custom_styles(st)
init_db()
session_id = get_or_create_session_id(st)

st.markdown(
    """
    <div class="newsroom-header">
        <h1>Editorial Review Desk</h1>
        <p>Inspect low-confidence, overlapping, or low-coverage articles and record verified human editorial decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Filter bar
f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
with f1:
    status_filter = st.selectbox(
        "Review Queue Filter",
        options=["pending", "completed", "all"],
        format_func=lambda x: {
            "pending": "Pending Manual Review",
            "completed": "Completed Reviews",
            "all": "All Classified Articles",
        }[x],
    )
with f2:
    session_only = st.checkbox("Show current browser session only", value=False)
with f3:
    unused_fb = get_verified_feedback(unused_only=True)
    st.info(
        f"**Verified Feedback Buffer:** `{len(unused_fb)}` verified article(s) queued for controlled retraining "
        "(`python -m src.retrain_model`)."
    )

records = get_predictions(
    session_id=session_id if session_only else None,
    review_status=status_filter,
    limit=100,
)

if not records:
    st.success("No articles match the selected editorial filter.")
    st.caption(
        "Tip: Submit an ambiguous or short article in **Classify News** (e.g., *'Government increases taxes on large companies'* "
        "or *'Cricket player appears in a Bollywood movie'*) to route it here."
    )
    st.stop()

for rec in records:
    pred_id = rec["id"]
    pred_cat = rec["predicted_category"]
    sec_cat = rec["second_category"]
    conf_pct = rec["confidence"] * 100.0
    sec_pct = (rec["second_confidence"] or 0.0) * 100.0
    rev_status = rec["review_status"]

    status_badge = {
        "pending_review": "🟡 Pending Review",
        "approved": "🟢 Approved",
        "corrected": "🔵 Corrected",
        "auto_accepted": "⚪ Auto-Accepted",
    }.get(rev_status, rev_status)

    expander_title = (
        f"{status_badge} | {rec['article_uid']} — {rec['headline'][:70]} "
        f"(Predicted: {format_category(pred_cat)} {conf_pct:.1f}%)"
    )

    with st.expander(expander_title, expanded=(rev_status == "pending_review")):
        left, right = st.columns([1.35, 1])

        with left:
            st.markdown(f"**Headline:** {rec['headline']}")
            st.markdown(f"**Article Content:**\n\n{rec['article_text'] or '*(Headline-only submission)*'}")
            st.markdown(
                f"**Predicted:** {category_badge_html(pred_cat)} ({conf_pct:.2f}%) &nbsp;|&nbsp; "
                f"**Alternative:** {format_category(sec_cat)} ({sec_pct:.2f}%)",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Submitted: `{rec['created_at']}` | Vocab Coverage: `{rec['vocab_coverage']*100:.1f}%` "
                f"({rec['recognized_tokens']}/{rec['total_tokens']} tokens)"
            )
            if rec["review_reason"]:
                st.warning(f"**Review Reason:** {rec['review_reason']}")

        with right:
            if rev_status in {"approved", "corrected"}:
                st.success(
                    f"**Reviewed Final Section:** {format_category(rec['final_category'])}"
                    + (
                        f" (Secondary: {format_category(rec['secondary_category'])})"
                        if rec.get("secondary_category")
                        else ""
                    )
                )
            with st.form(f"review_form_{pred_id}"):
                default_idx = TARGET_CATEGORIES.index(pred_cat) if pred_cat in TARGET_CATEGORIES else 0
                selected_final = st.selectbox(
                    "Final Primary Category",
                    options=TARGET_CATEGORIES,
                    index=default_idx,
                    format_func=format_category,
                    key=f"final_{pred_id}",
                )
                sec_options = ["none"] + [c for c in TARGET_CATEGORIES]
                selected_secondary = st.selectbox(
                    "Optional Secondary Category (if overlapping)",
                    options=sec_options,
                    format_func=lambda x: "None" if x == "none" else format_category(x),
                    key=f"sec_{pred_id}",
                )
                remarks = st.text_input(
                    "Editor Remarks",
                    placeholder="e.g., Sports personality commercial deal -> Business primary, Sports secondary",
                    key=f"rem_{pred_id}",
                )
                reviewer_name = st.text_input("Editor Name", value="Senior News Editor", key=f"ed_{pred_id}")

                btn1, btn2 = st.columns(2)
                approve_btn = btn1.form_submit_button("Approve Prediction", type="primary", width='stretch')
                correct_btn = btn2.form_submit_button("Save Correction", width='stretch')

                if approve_btn:
                    submit_editorial_review(
                        prediction_id=pred_id,
                        approved_category=pred_cat,
                        editor_action="approved",
                        secondary_category=selected_secondary,
                        remarks=remarks,
                        reviewed_by=reviewer_name,
                    )
                    st.success(f"Approved prediction ({format_category(pred_cat)}) and stored verified feedback.")
                    st.rerun()

                if correct_btn:
                    action = "approved" if selected_final == pred_cat else "corrected"
                    submit_editorial_review(
                        prediction_id=pred_id,
                        approved_category=selected_final,
                        editor_action=action,
                        secondary_category=selected_secondary,
                        remarks=remarks,
                        reviewed_by=reviewer_name,
                    )
                    st.success(f"Saved editorial decision ({format_category(selected_final)}) to database.")
                    st.rerun()
