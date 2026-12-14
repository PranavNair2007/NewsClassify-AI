"""Integration tests for model loading, single/bulk prediction, and edge cases."""

import pandas as pd
import pytest

from src.predict import classify_article, classify_batch, load_model_bundle


@pytest.fixture(scope="module")
def model_bundle():
    return load_model_bundle()


def test_model_loads_cleanly(model_bundle):
    pipeline, metadata = model_bundle
    assert "preprocessor" in pipeline.named_steps
    assert "vectorizer" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert set(metadata["categories"]) == {"business", "entertainment", "politics", "sports"}


@pytest.mark.parametrize(
    "headline,body,expected",
    [
        (
            "National cricket squad clinches championship trophy",
            "The cricket captain hit an unbeaten century in the tournament final at the packed stadium.",
            "sports",
        ),
        (
            "Prime Minister debates election budget bill in parliament",
            "Opposition lawmakers questioned the government minister over general election tax policy.",
            "politics",
        ),
        (
            "Bank shares rise after quarterly corporate profit growth",
            "Investors welcomed strong company revenue, merger plans, and steady central bank interest rates.",
            "business",
        ),
        (
            "Award-winning film director releases new cinema soundtrack",
            "The movie swept best picture at the film festival and topped weekend box office ticket sales.",
            "entertainment",
        ),
    ],
)
def test_four_category_predictions(model_bundle, headline, body, expected):
    pipeline, metadata = model_bundle
    res = classify_article(headline, body, pipeline=pipeline, metadata=metadata)
    assert res["predicted_category"] == expected
    assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_ambiguous_article_returns_top_two_categories(model_bundle):
    pipeline, metadata = model_bundle
    res = classify_article(
        "Government increases taxes on large companies",
        "Parliamentary finance bill affects corporate profits and investor dividends.",
        pipeline=pipeline,
        metadata=metadata,
    )
    top_two = {res["predicted_category"], res["second_category"]}
    assert "politics" in top_two or "business" in top_two
    assert len(res["probabilities"]) == 4


def test_empty_input_raises_validation_error(model_bundle):
    pipeline, metadata = model_bundle
    with pytest.raises(ValueError):
        classify_article("   ", "", pipeline=pipeline, metadata=metadata)


def test_extremely_short_unknown_special_and_numeric_inputs(model_bundle):
    pipeline, metadata = model_bundle
    for text in [
        "Hi",
        "zxqwert yuiopasdf ghjklzxcv",
        "!@#$%^&*()_+-={}[]",
        "1234567890 987654321",
    ]:
        res = classify_article(text, "", pipeline=pipeline, metadata=metadata)
        assert res["needs_review"] is True
        assert res["decision_status"] in {"uncertain", "editorial_review"}


def test_very_long_article(model_bundle):
    pipeline, metadata = model_bundle
    long_body = ("The central bank raised interest rates after corporate earnings and stock market growth. ") * 250
    res = classify_article("Stock markets react to bank policy", long_body, pipeline=pipeline, metadata=metadata)
    assert res["predicted_category"] == "business"
    assert res["latency_ms"] >= 0.0


def test_bulk_csv_classification_and_missing_row_handling(model_bundle):
    pipeline, metadata = model_bundle
    df = pd.DataFrame(
        [
            {"title": "Football team wins cup final", "text": "Striker scored twice in extra time."},
            {"title": "", "text": ""},
            {"title": "Parliament passes election bill", "text": "MPs voted after cabinet debate."},
        ]
    )
    out = classify_batch(df, title_col="title", text_col="text", pipeline=pipeline, metadata=metadata)
    assert len(out) == 3
    assert out.loc[0, "predicted_category"] == "sports"
    assert out.loc[1, "decision_status"] == "uncertain"
    assert bool(out.loc[1, "needs_review"]) is True
    assert out.loc[2, "predicted_category"] == "politics"
