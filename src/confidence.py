"""Confidence-based editorial decision engine and worked Naive Bayes calculator."""

from __future__ import annotations

from typing import Any, Dict, List

DEFAULT_AUTO_THRESHOLD = 0.80
DEFAULT_UNCERTAIN_THRESHOLD = 0.60
DEFAULT_MARGIN_THRESHOLD = 0.15
DEFAULT_MIN_RECOGNIZED_TOKENS = 2
DEFAULT_MIN_VOCAB_COVERAGE = 0.20


def evaluate_prediction_confidence(
    probabilities: Dict[str, float],
    recognized_tokens: int,
    total_tokens: int,
    auto_threshold: float = DEFAULT_AUTO_THRESHOLD,
    uncertain_threshold: float = DEFAULT_UNCERTAIN_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    min_recognized_tokens: int = DEFAULT_MIN_RECOGNIZED_TOKENS,
    min_vocab_coverage: float = DEFAULT_MIN_VOCAB_COVERAGE,
) -> Dict[str, Any]:
    """Apply newsroom confidence, overlap, and vocabulary-coverage rules.

    Returns decision metadata without ever hiding low-coverage or ambiguous warnings.
    """
    sorted_probs = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top1_cat, top1_prob = sorted_probs[0]
    top2_cat, top2_prob = sorted_probs[1] if len(sorted_probs) > 1 else (None, 0.0)
    margin = float(top1_prob - top2_prob)
    vocab_coverage = (recognized_tokens / total_tokens) if total_tokens > 0 else 0.0

    is_overlapping = margin < margin_threshold
    reasons: List[str] = []

    if total_tokens == 0 or recognized_tokens == 0:
        return {
            "predicted_category": top1_cat,
            "confidence": float(top1_prob),
            "second_category": top2_cat,
            "second_confidence": float(top2_prob),
            "margin": margin,
            "vocab_coverage": float(vocab_coverage),
            "is_overlapping": is_overlapping,
            "needs_review": True,
            "decision_status": "uncertain",
            "decision_label": "Uncertain — Manual Review Required",
            "review_reason": (
                "No recognized news vocabulary found in input (empty, numeric-only, "
                "stop-words only, or completely out-of-vocabulary words)."
            ),
        }

    low_vocab = recognized_tokens < min_recognized_tokens or (
        total_tokens >= 6 and vocab_coverage < min_vocab_coverage
    )
    if low_vocab:
        reasons.append(
            f"Low vocabulary coverage ({recognized_tokens}/{total_tokens} recognized words; "
            f"{vocab_coverage * 100:.1f}%)"
        )

    if is_overlapping:
        reasons.append(
            f"Overlapping categories: top-two margin is {margin * 100:.1f} percentage points "
            f"(< {margin_threshold * 100:.0f} pp)"
        )

    if top1_prob < uncertain_threshold:
        reasons.append(
            f"Low confidence ({top1_prob * 100:.1f}% < {uncertain_threshold * 100:.0f}%)"
        )
        return {
            "predicted_category": top1_cat,
            "confidence": float(top1_prob),
            "second_category": top2_cat,
            "second_confidence": float(top2_prob),
            "margin": margin,
            "vocab_coverage": float(vocab_coverage),
            "is_overlapping": is_overlapping,
            "needs_review": True,
            "decision_status": "uncertain",
            "decision_label": "Uncertain — Editorial Review Required",
            "review_reason": "; ".join(reasons),
        }

    if low_vocab or is_overlapping or top1_prob < auto_threshold:
        if top1_prob < auto_threshold and not low_vocab:
            reasons.append(
                f"Moderate confidence ({top1_prob * 100:.1f}% < {auto_threshold * 100:.0f}% auto-publish threshold)"
            )
        return {
            "predicted_category": top1_cat,
            "confidence": float(top1_prob),
            "second_category": top2_cat,
            "second_confidence": float(top2_prob),
            "margin": margin,
            "vocab_coverage": float(vocab_coverage),
            "is_overlapping": is_overlapping,
            "needs_review": True,
            "decision_status": "editorial_review",
            "decision_label": "Editorial Review Required",
            "review_reason": "; ".join(reasons),
        }

    return {
        "predicted_category": top1_cat,
        "confidence": float(top1_prob),
        "second_category": top2_cat,
        "second_confidence": float(top2_prob),
        "margin": margin,
        "vocab_coverage": float(vocab_coverage),
        "is_overlapping": False,
        "needs_review": False,
        "decision_status": "auto_categorised",
        "decision_label": "Auto-Categorised (High Confidence)",
        "review_reason": "Passed confidence, category-margin, and vocabulary-coverage checks.",
    }


def compute_worked_naive_bayes_example(
    sports_docs: int = 60,
    politics_docs: int = 40,
    vocab_size: int = 10,
    total_sports_words: int = 100,
    total_politics_words: int = 80,
    alpha: float = 1.0,
    word_counts: Dict[str, Dict[str, int]] | None = None,
) -> Dict[str, Any]:
    """Programmatically verify and compute the mandatory two-class worked example.

    Default parameters match Section 10 ("Cricket team wins"):
    Sports = 60 docs, Politics = 40 docs, V = 10, N_sports = 100, N_politics = 80, alpha = 1.
    """
    if word_counts is None:
        word_counts = {
            "cricket": {"sports": 20, "politics": 0},
            "team": {"sports": 15, "politics": 2},
            "wins": {"sports": 10, "politics": 1},
        }

    total_docs = sports_docs + politics_docs
    if total_docs <= 0:
        raise ValueError("Total number of articles must be positive.")
    if vocab_size <= 0 or total_sports_words <= 0 or total_politics_words <= 0:
        raise ValueError("Vocabulary size and total word counts must be positive.")
    if alpha < 0:
        raise ValueError("Laplace smoothing parameter alpha cannot be negative.")

    prior_sports = sports_docs / total_docs
    prior_politics = politics_docs / total_docs

    denom_sports = total_sports_words + alpha * vocab_size
    denom_politics = total_politics_words + alpha * vocab_size

    word_details: List[Dict[str, Any]] = []
    likelihood_prod_sports = 1.0
    likelihood_prod_politics = 1.0
    unsmoothed_prod_sports = 1.0
    unsmoothed_prod_politics = 1.0

    for word, counts in word_counts.items():
        c_sports = int(counts["sports"])
        c_politics = int(counts["politics"])
        if c_sports < 0 or c_politics < 0:
            raise ValueError(f"Word counts for '{word}' cannot be negative.")

        p_w_sports = (c_sports + alpha) / denom_sports
        p_w_politics = (c_politics + alpha) / denom_politics
        likelihood_prod_sports *= p_w_sports
        likelihood_prod_politics *= p_w_politics

        unsmoothed_prod_sports *= c_sports / total_sports_words
        unsmoothed_prod_politics *= c_politics / total_politics_words

        word_details.append(
            {
                "word": word,
                "sports_count": c_sports,
                "politics_count": c_politics,
                "p_word_given_sports": p_w_sports,
                "p_word_given_politics": p_w_politics,
                "sports_numerator": c_sports + alpha,
                "sports_denominator": denom_sports,
                "politics_numerator": c_politics + alpha,
                "politics_denominator": denom_politics,
                "unsmoothed_p_sports": c_sports / total_sports_words,
                "unsmoothed_p_politics": c_politics / total_politics_words,
            }
        )

    score_sports = prior_sports * likelihood_prod_sports
    score_politics = prior_politics * likelihood_prod_politics
    score_sum = score_sports + score_politics

    if score_sum > 0:
        prob_sports = score_sports / score_sum
        prob_politics = score_politics / score_sum
    else:
        prob_sports = 0.0
        prob_politics = 0.0

    unsmoothed_score_sports = prior_sports * unsmoothed_prod_sports
    unsmoothed_score_politics = prior_politics * unsmoothed_prod_politics

    predicted = "Sports" if prob_sports >= prob_politics else "Politics"

    return {
        "inputs": {
            "sports_docs": sports_docs,
            "politics_docs": politics_docs,
            "total_docs": total_docs,
            "vocab_size": vocab_size,
            "total_sports_words": total_sports_words,
            "total_politics_words": total_politics_words,
            "alpha": alpha,
        },
        "priors": {
            "sports": prior_sports,
            "politics": prior_politics,
        },
        "word_likelihoods": word_details,
        "scores": {
            "sports_unnormalized": score_sports,
            "politics_unnormalized": score_politics,
            "total_score": score_sum,
            "sports_probability": prob_sports,
            "politics_probability": prob_politics,
            "sports_percentage": prob_sports * 100.0,
            "politics_percentage": prob_politics * 100.0,
        },
        "unsmoothed": {
            "sports_score": unsmoothed_score_sports,
            "politics_score": unsmoothed_score_politics,
        },
        "predicted_category": predicted,
    }
