"""Automated Streamlit AppTest suite verifying all 9 NewsClassify AI pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALL_PAGES = [
    "app.py",
    "pages/1_Classify_News.py",
    "pages/2_Bulk_Classification.py",
    "pages/3_Dataset_EDA.py",
    "pages/4_Model_Performance.py",
    "pages/5_Naive_Bayes_Explained.py",
    "pages/6_Editorial_Review.py",
    "pages/7_Prediction_History.py",
    "pages/8_About_Project.py",
]


@pytest.mark.parametrize("page_path", ALL_PAGES)
def test_all_streamlit_pages_load_without_exception(page_path: str):
    at = AppTest.from_file(PROJECT_ROOT / page_path, default_timeout=45).run()
    assert not at.exception, f"Page {page_path} raised exception: {[e.value for e in at.exception]}"


def test_classify_news_and_validation_error(tmp_path, monkeypatch):
    import src.database as db_mod

    test_db = tmp_path / "ui_test.db"
    orig_get_conn = db_mod.get_connection
    monkeypatch.setattr(db_mod, "get_connection", lambda db_path=test_db: orig_get_conn(test_db))

    at = AppTest.from_file(PROJECT_ROOT / "pages/1_Classify_News.py", default_timeout=20).run()
    assert not at.exception

    # Empty submission should show validation error
    at.button[0].click().run()
    assert len(at.error) >= 1

    # Valid sports article submission (set form inputs before clicking submit)
    at.text_input[0].set_value("National cricket team wins championship trophy")
    at.text_area[0].set_value(
        "The cricket captain scored an unbeaten century in the final match at the stadium."
    )
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert "last_classification_result" in at.session_state
    assert at.session_state["last_classification_result"]["predicted_category"] == "sports"


def test_naive_bayes_interactive_calculator():
    at = AppTest.from_file(PROJECT_ROOT / "pages/5_Naive_Bayes_Explained.py", default_timeout=45).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 3


def test_navigation_from_home_dashboard_renders_content():
    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45).run()
    assert not at.exception
    # Home Dashboard should visibly render header and KPI cards
    all_md = "\n".join(m.value for m in at.markdown)
    assert "NewsClassify AI" in all_md
    assert "Dataset Articles" in all_md
    # Navigate to Classify News page via st.navigation
    at.switch_page("pages/1_Classify_News.py").run()
    assert not at.exception
