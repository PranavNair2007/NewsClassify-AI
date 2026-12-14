"""Inference and batch classification module for NewsClassify AI."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.confidence import (
    DEFAULT_AUTO_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_MIN_RECOGNIZED_TOKENS,
    DEFAULT_UNCERTAIN_THRESHOLD,
    evaluate_prediction_confidence,
)
from src.preprocessing import combine_headline_and_text
from src.utils import METADATA_PATH, MODEL_PATH, load_json


def load_model_bundle() -> Tuple[Pipeline, Dict[str, Any]]:
    """Load the saved Joblib pipeline and model metadata JSON."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model file not found at {MODEL_PATH}. Run `python -m src.train_model` first."
        )
    pipeline: Pipeline = joblib.load(MODEL_PATH)
    metadata: Dict[str, Any] = load_json(METADATA_PATH, default={})
    return pipeline, metadata


def _extract_supporting_tokens(
    pipeline: Pipeline,
    tokens: List[str],
    predicted_category: str,
    top_n: int = 8,
) -> List[Dict[str, Any]]:
    """Identify input tokens with strongest positive log-likelihood evidence for predicted_category.

    Represents statistical Naive Bayes token log-likelihood ratios (not causal reasons).
    """
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    vocab = vectorizer.vocabulary_
    classes = list(classifier.classes_)
    if predicted_category not in classes:
        return []

    pred_idx = classes.index(predicted_category)
    log_probs = classifier.feature_log_prob_  # shape: (n_classes, n_features)
    other_indices = [i for i in range(len(classes)) if i != pred_idx]

    token_counts = Counter(tokens)
    evidence: List[Dict[str, Any]] = []
    for tok, count in token_counts.items():
        if tok not in vocab:
            continue
        feat_idx = vocab[tok]
        pred_lp = float(log_probs[pred_idx, feat_idx])
        other_mean_lp = float(np.mean(log_probs[other_indices, feat_idx])) if other_indices else 0.0
        log_odds_lift = (pred_lp - other_mean_lp) * count
        evidence.append(
            {
                "token": tok,
                "count_in_article": int(count),
                "log_likelihood_lift": round(log_odds_lift, 3),
            }
        )

    evidence.sort(key=lambda x: x["log_likelihood_lift"], reverse=True)
    return evidence[:top_n]


def classify_article(
    headline: str,
    article_text: str,
    pipeline: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify a single news headline/article and apply editorial confidence checks."""
    if pipeline is None or metadata is None:
        loaded_pipe, loaded_meta = load_model_bundle()
        pipeline = pipeline or loaded_pipe
        metadata = metadata or loaded_meta

    combined_raw = combine_headline_and_text(headline, article_text)
    if not combined_raw.strip():
        raise ValueError("Please provide a news headline or article text before classifying.")

    t0 = time.perf_counter()
    preprocessor = pipeline.named_steps["preprocessor"]
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]

    processed_list = preprocessor.transform([combined_raw])
    processed_text = processed_list[0]
    tokens = processed_text.split() if processed_text else []
    vocab = vectorizer.vocabulary_
    recognized_tokens = [t for t in tokens if t in vocab]
    unknown_tokens = [t for t in tokens if t not in vocab]

    X_vec = vectorizer.transform(processed_list)
    probs = classifier.predict_proba(X_vec)[0]
    classes = list(classifier.classes_)
    prob_dict = {str(cls): float(p) for cls, p in zip(classes, probs)}
    latency_ms = (time.perf_counter() - t0) * 1000.0

    thresholds = metadata.get("confidence_thresholds", {})
    decision = evaluate_prediction_confidence(
        probabilities=prob_dict,
        recognized_tokens=len(recognized_tokens),
        total_tokens=len(tokens),
        auto_threshold=float(thresholds.get("auto_threshold", DEFAULT_AUTO_THRESHOLD)),
        uncertain_threshold=float(thresholds.get("uncertain_threshold", DEFAULT_UNCERTAIN_THRESHOLD)),
        margin_threshold=float(thresholds.get("margin_threshold", DEFAULT_MARGIN_THRESHOLD)),
        min_recognized_tokens=int(thresholds.get("min_recognized_tokens", DEFAULT_MIN_RECOGNIZED_TOKENS)),
    )

    supporting_tokens = _extract_supporting_tokens(
        pipeline, recognized_tokens, decision["predicted_category"], top_n=8
    )

    return {
        **decision,
        "probabilities": prob_dict,
        "processed_text": processed_text,
        "total_tokens": len(tokens),
        "recognized_tokens": len(recognized_tokens),
        "unknown_tokens_count": len(unknown_tokens),
        "sample_unknown_tokens": sorted(set(unknown_tokens))[:10],
        "supporting_tokens": supporting_tokens,
        "latency_ms": round(latency_ms, 3),
        "model_version": metadata.get("model_version", "v1.0.0"),
    }


def classify_batch(
    df: pd.DataFrame,
    title_col: Optional[str],
    text_col: Optional[str],
    pipeline: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Classify every row of a DataFrame and return an enriched results DataFrame."""
    if pipeline is None or metadata is None:
        loaded_pipe, loaded_meta = load_model_bundle()
        pipeline = pipeline or loaded_pipe
        metadata = metadata or loaded_meta

    total = len(df)
    records: List[Dict[str, Any]] = []

    for idx, (_, row) in enumerate(df.iterrows()):
        headline = "" if not title_col or pd.isna(row[title_col]) else str(row[title_col]).strip()
        body = "" if not text_col or pd.isna(row[text_col]) else str(row[text_col]).strip()

        if not headline and not body:
            records.append(
                {
                    "row_number": idx + 1,
                    "headline": "(Empty Row)",
                    "predicted_category": "uncertain",
                    "confidence_pct": 0.0,
                    "second_category": "-",
                    "second_confidence_pct": 0.0,
                    "vocab_coverage_pct": 0.0,
                    "decision_status": "uncertain",
                    "needs_review": True,
                    "review_reason": "Empty headline and article text.",
                    "latency_ms": 0.0,
                }
            )
        else:
            res = classify_article(headline, body, pipeline=pipeline, metadata=metadata)
            records.append(
                {
                    "row_number": idx + 1,
                    "headline": headline if headline else body[:80],
                    "predicted_category": res["predicted_category"],
                    "confidence_pct": round(res["confidence"] * 100.0, 2),
                    "second_category": res["second_category"],
                    "second_confidence_pct": round(res["second_confidence"] * 100.0, 2),
                    "vocab_coverage_pct": round(res["vocab_coverage"] * 100.0, 1),
                    "decision_status": res["decision_status"],
                    "needs_review": res["needs_review"],
                    "review_reason": res["review_reason"],
                    "latency_ms": res["latency_ms"],
                }
            )

        if progress_callback is not None:
            progress_callback(idx + 1, total)

    return pd.DataFrame(records)
