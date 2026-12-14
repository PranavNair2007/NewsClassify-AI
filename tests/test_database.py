"""Unit tests for SQLite persistence, editorial review, and feedback logging."""

from pathlib import Path

from src.database import (
    get_dashboard_counts,
    get_predictions,
    get_verified_feedback,
    init_db,
    log_prediction,
    mark_feedback_used,
    register_model_version,
    submit_editorial_review,
)


def _sample_result(needs_review: bool = True):
    return {
        "predicted_category": "politics",
        "confidence": 0.64,
        "second_category": "business",
        "second_confidence": 0.31,
        "probabilities": {"politics": 0.64, "business": 0.31, "sports": 0.03, "entertainment": 0.02},
        "decision_status": "editorial_review" if needs_review else "auto_categorised",
        "needs_review": needs_review,
        "review_reason": "Moderate confidence" if needs_review else "Passed",
        "vocab_coverage": 0.85,
        "recognized_tokens": 6,
        "total_tokens": 7,
        "latency_ms": 1.2,
        "model_version": "v1.0.0",
    }


def test_database_persistence_and_editorial_workflow(tmp_path: Path):
    db_file = tmp_path / "test_newsroom.db"
    init_db(db_file)

    pred_id = log_prediction(
        _sample_result(needs_review=True),
        headline="Government increases taxes on large companies",
        article_text="Finance minister announced corporate tax bill.",
        session_id="sess-1",
        db_path=db_file,
    )
    assert pred_id > 0

    counts = get_dashboard_counts(session_id="sess-1", db_path=db_file)
    assert counts["total_classified"] == 1
    assert counts["pending_review"] == 1

    # Editor corrects Politics -> Business with secondary Politics
    submit_editorial_review(
        prediction_id=pred_id,
        approved_category="business",
        editor_action="corrected",
        secondary_category="politics",
        remarks="Primary focus is corporate taxation",
        reviewed_by="Editor A",
        db_path=db_file,
    )

    counts_after = get_dashboard_counts(session_id="sess-1", db_path=db_file)
    assert counts_after["pending_review"] == 0
    assert counts_after["reviewed_count"] == 1

    rows = get_predictions(session_id="sess-1", review_status="completed", db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["final_category"] == "business"
    assert rows[0]["secondary_category"] == "politics"
    assert rows[0]["review_status"] == "corrected"

    fb = get_verified_feedback(unused_only=True, db_path=db_file)
    assert len(fb) == 1
    assert fb[0]["verified_category"] == "business"

    mark_feedback_used([fb[0]["id"]], db_path=db_file)
    assert get_verified_feedback(unused_only=True, db_path=db_file) == []


def test_search_and_model_version_registration(tmp_path: Path):
    db_file = tmp_path / "test_versions.db"
    init_db(db_file)
    log_prediction(
        _sample_result(needs_review=False),
        headline="Cricket star wins award",
        article_text="Tournament victory celebrated.",
        session_id="sess-2",
        db_path=db_file,
    )

    # Search injection safety check (parameterized query)
    rows_inj = get_predictions(search_query="'; DROP TABLE predictions; --", db_path=db_file)
    assert rows_inj == []
    rows_ok = get_predictions(search_query="Cricket", db_path=db_file)
    assert len(rows_ok) == 1

    register_model_version(
        version="v1.0.0",
        accuracy=0.98,
        macro_f1=0.98,
        alpha=0.1,
        confidence_threshold=0.80,
        training_samples=1200,
        db_path=db_file,
    )
