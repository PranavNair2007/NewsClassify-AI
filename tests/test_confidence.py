"""Unit tests for confidence decision rules and worked Naive Bayes math."""

import pytest

from src.confidence import (
    compute_worked_naive_bayes_example,
    evaluate_prediction_confidence,
)


def test_auto_categorised_high_confidence():
    probs = {"sports": 0.92, "politics": 0.04, "business": 0.03, "entertainment": 0.01}
    res = evaluate_prediction_confidence(probs, recognized_tokens=10, total_tokens=12)
    assert res["decision_status"] == "auto_categorised"
    assert res["needs_review"] is False
    assert res["predicted_category"] == "sports"


def test_threshold_boundaries_exact():
    # Exact 80% with wide margin -> auto
    probs_80 = {"business": 0.80, "politics": 0.10, "sports": 0.05, "entertainment": 0.05}
    res_80 = evaluate_prediction_confidence(probs_80, recognized_tokens=5, total_tokens=6)
    assert res_80["decision_status"] == "auto_categorised"
    assert res_80["needs_review"] is False

    # Just below 80% -> editorial_review
    probs_79 = {"business": 0.79, "politics": 0.11, "sports": 0.05, "entertainment": 0.05}
    res_79 = evaluate_prediction_confidence(probs_79, recognized_tokens=5, total_tokens=6)
    assert res_79["decision_status"] == "editorial_review"
    assert res_79["needs_review"] is True

    # Below 60% -> uncertain
    probs_59 = {"business": 0.59, "politics": 0.21, "sports": 0.10, "entertainment": 0.10}
    res_59 = evaluate_prediction_confidence(probs_59, recognized_tokens=5, total_tokens=6)
    assert res_59["decision_status"] == "uncertain"
    assert res_59["needs_review"] is True


def test_overlapping_categories_margin_below_15pp():
    # 80% vs 66% isn't possible (sum=1), e.g., 52% vs 42% (or 56% vs 43% -> margin 13 pp < 15 pp)
    probs = {"politics": 0.56, "business": 0.43, "sports": 0.005, "entertainment": 0.005}
    res = evaluate_prediction_confidence(probs, recognized_tokens=10, total_tokens=10)
    assert res["is_overlapping"] is True
    assert res["needs_review"] is True

    # High confidence edge: e.g., custom auto_threshold=0.50, margin=12pp still triggers overlap!
    res_custom = evaluate_prediction_confidence(
        probs, recognized_tokens=10, total_tokens=10, auto_threshold=0.50
    )
    assert res_custom["needs_review"] is True
    assert res_custom["decision_status"] == "uncertain"  # because < 0.60


def test_zero_or_very_few_recognized_tokens_flagged():
    probs = {"politics": 0.99, "business": 0.01, "sports": 0.0, "entertainment": 0.0}
    res_zero = evaluate_prediction_confidence(probs, recognized_tokens=0, total_tokens=5)
    assert res_zero["decision_status"] == "uncertain"
    assert res_zero["needs_review"] is True

    res_one = evaluate_prediction_confidence(probs, recognized_tokens=1, total_tokens=5)
    assert res_one["decision_status"] == "editorial_review"
    assert res_one["needs_review"] is True


def test_mandatory_worked_naive_bayes_example():
    res = compute_worked_naive_bayes_example()
    assert res["priors"]["sports"] == pytest.approx(0.6)
    assert res["priors"]["politics"] == pytest.approx(0.4)

    expected_sports_score = 0.6 * (21 / 110) * (16 / 110) * (11 / 110)
    expected_politics_score = 0.4 * (1 / 90) * (3 / 90) * (2 / 90)
    assert res["scores"]["sports_unnormalized"] == pytest.approx(expected_sports_score)
    assert res["scores"]["politics_unnormalized"] == pytest.approx(expected_politics_score)
    assert res["scores"]["sports_percentage"] + res["scores"]["politics_percentage"] == pytest.approx(100.0)
    assert res["predicted_category"] == "Sports"
    # Zero-frequency problem check without smoothing
    assert res["unsmoothed"]["politics_score"] == 0.0
