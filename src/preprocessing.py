"""Reusable text preprocessing pipeline for NewsClassify AI.

Applies identical cleaning, tokenization, and stop-word filtering during both
model training and live inference while preserving meaningful news-domain terms.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Domain terms that appear in sklearn's default Glasgow stop-word list but carry
# strong topical signal in news (e.g., parliamentary "bill", financial "interest",
# entertainment "show", "us" politics/economy, numerical scale words).
PRESERVED_NEWS_TERMS = {
    "bill",
    "interest",
    "show",
    "part",
    "fire",
    "system",
    "top",
    "move",
    "back",
    "call",
    "us",
    "may",
    "new",
    "first",
    "last",
    "next",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundred",
    "million",
    "billion",
}

NEWS_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - PRESERVED_NEWS_TERMS)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

PREPROCESSING_STEPS_EXPLAINED = [
    {
        "step": "1. Missing & Invalid Record Removal",
        "reason": "Drops empty rows or invalid labels before splitting so training targets remain reliable.",
    },
    {
        "step": "2. Exact & Near-Duplicate Removal",
        "reason": "Prevents identical syndicated articles from leaking across train/validation/test splits and inflating metrics.",
    },
    {
        "step": "3. Lowercasing",
        "reason": "Unifies 'Cricket' and 'cricket' into a single vocabulary feature, avoiding duplicate dimensions.",
    },
    {
        "step": "4. HTML Tag & Entity Removal",
        "reason": "Strips web markup (e.g., <p>, &amp;) that reflects page formatting rather than news topic.",
    },
    {
        "step": "5. URL & Email Removal",
        "reason": "Removes hyperlinked web addresses and reporter contact strings that add vocabulary noise.",
    },
    {
        "step": "6. Punctuation & Special Character Removal",
        "reason": "Removes symbols and isolated digits while keeping alphabetic words that drive topical classification.",
    },
    {
        "step": "7. Whitespace Normalization & Tokenization",
        "reason": "Collapses extra spaces/newlines and splits text into clean word tokens.",
    },
    {
        "step": "8. News-Aware Stop-Word Removal",
        "reason": "Removes frequent filler words ('the', 'is', 'of') while preserving domain terms like 'bill', 'interest', 'show', and 'us'.",
    },
    {
        "step": "9. Headline + Body Combination",
        "reason": "Combines headline and article body (weighting headline context alongside body content) into a unified input.",
    },
]


def combine_headline_and_text(title: Optional[str], text: Optional[str]) -> str:
    """Combine article headline and body safely, handling missing values."""
    title_str = "" if title is None else str(title).strip()
    text_str = "" if text is None else str(text).strip()
    if title_str.lower() == "nan":
        title_str = ""
    if text_str.lower() == "nan":
        text_str = ""

    if title_str and text_str:
        # Avoid duplicating the title if the article text already starts with it
        if text_str.lower().startswith(title_str.lower()):
            return text_str
        return f"{title_str}. {text_str}"
    return title_str or text_str


def preprocess_text(
    text: Optional[str],
    remove_stopwords: bool = True,
    min_token_length: int = 2,
) -> str:
    """Clean, tokenize, and normalize a news article or headline string.

    Returns an empty string when input is None, empty, numeric-only, or
    contains only stop words.
    """
    if text is None:
        return ""
    raw = str(text)
    if not raw or raw.strip().lower() == "nan":
        return ""

    # Unescape HTML entities and strip HTML tags
    cleaned = html.unescape(raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)

    # Remove URLs and email addresses
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)

    # Lowercase and keep alphabetic tokens
    cleaned = cleaned.lower()
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = cleaned.split()
    filtered_tokens: List[str] = []
    for tok in tokens:
        if len(tok) < min_token_length:
            continue
        if remove_stopwords and tok in NEWS_STOP_WORDS:
            continue
        filtered_tokens.append(tok)

    return " ".join(filtered_tokens)


def tokenize_text(text: Optional[str], remove_stopwords: bool = True) -> List[str]:
    """Return preprocessed word tokens for a given text."""
    processed = preprocess_text(text, remove_stopwords=remove_stopwords)
    return processed.split() if processed else []


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer applying NewsClassify AI preprocessing."""

    def __init__(self, remove_stopwords: bool = True, min_token_length: int = 2) -> None:
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

    def fit(self, X: Sequence[str], y: Optional[Sequence[str]] = None) -> "TextPreprocessor":
        """Stateless transformer; returns self."""
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        """Preprocess an iterable of raw news documents."""
        if isinstance(X, np.ndarray):
            X = X.tolist()
        return [
            preprocess_text(
                item,
                remove_stopwords=self.remove_stopwords,
                min_token_length=self.min_token_length,
            )
            for item in X
        ]
