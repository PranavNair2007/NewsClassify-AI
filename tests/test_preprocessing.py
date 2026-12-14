"""Unit tests for text preprocessing and headline/body combination."""

from src.preprocessing import (
    TextPreprocessor,
    combine_headline_and_text,
    preprocess_text,
    tokenize_text,
)


def test_mandatory_cricket_example():
    raw = "The Indian cricket team has won the final match of the tournament!"
    assert preprocess_text(raw) == "indian cricket team won final match tournament"


def test_html_url_and_special_chars_removed():
    raw = "<p>Breaking &amp; Urgent! Visit https://news.example.com/123 for #election updates @2026!!!</p>"
    cleaned = preprocess_text(raw)
    assert "http" not in cleaned
    assert "<p>" not in cleaned
    assert "election" in cleaned
    assert "updates" in cleaned


def test_preserves_meaningful_news_terms():
    raw = "Parliament passed the interest rate bill for US television show studios."
    tokens = tokenize_text(raw)
    for term in ["parliament", "interest", "bill", "us", "show"]:
        assert term in tokens


def test_empty_numeric_special_and_stopwords_only():
    assert preprocess_text("") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text("123456 7890") == ""
    assert preprocess_text("!@#$%^&*()_+-=") == ""
    assert preprocess_text("the and of in on at to for with") == ""


def test_combine_headline_and_text():
    assert combine_headline_and_text("Headline", "Body content") == "Headline. Body content"
    assert combine_headline_and_text("", "Only body") == "Only body"
    assert combine_headline_and_text("Only headline", None) == "Only headline"
    # Avoid duplicating headline when body already begins with it
    assert combine_headline_and_text("Title", "Title continues here") == "Title continues here"


def test_sklearn_transformer_compatibility():
    tp = TextPreprocessor()
    out = tp.fit_transform(["The team won the match!", "12345"])
    assert out == ["team won match", ""]
