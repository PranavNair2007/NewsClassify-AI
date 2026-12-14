"""Shared paths, constants, and UI helpers for NewsClassify AI."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
FEEDBACK_DIR: Path = DATA_DIR / "feedback"

RAW_DATA_PATH: Path = RAW_DATA_DIR / "bbc_raw.csv"
CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "bbc_cleaned.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
SAMPLE_ARTICLES_PATH: Path = DATA_DIR / "sample_articles.csv"

# Model paths
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_PATH: Path = MODELS_DIR / "news_classifier.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# Results & assets paths
RESULTS_DIR: Path = PROJECT_ROOT / "results"
METRICS_PATH: Path = RESULTS_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH: Path = RESULTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH: Path = RESULTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_PATH: Path = RESULTS_DIR / "model_comparison.csv"
THRESHOLD_ANALYSIS_PATH: Path = RESULTS_DIR / "threshold_analysis.csv"
MISCLASSIFIED_PATH: Path = RESULTS_DIR / "misclassified_articles.csv"

ASSETS_DIR: Path = PROJECT_ROOT / "assets"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"
CHARTS_DIR: Path = ASSETS_DIR / "charts"

# Database path
DATABASE_DIR: Path = PROJECT_ROOT / "database"
DB_PATH: Path = DATABASE_DIR / "newsroom.db"

# Categories
TARGET_CATEGORIES = ["business", "entertainment", "politics", "sports"]

CATEGORY_DISPLAY_NAMES: Dict[str, str] = {
    "politics": "Politics",
    "sports": "Sports",
    "business": "Business",
    "entertainment": "Entertainment",
}

CATEGORY_COLORS: Dict[str, str] = {
    "politics": "#2563EB",
    "sports": "#16A34A",
    "business": "#D97706",
    "entertainment": "#7C3AED",
}

CATEGORY_CSS_CLASS: Dict[str, str] = {
    "politics": "cat-politics",
    "sports": "cat-sports",
    "business": "cat-business",
    "entertainment": "cat-entertainment",
}


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FEEDBACK_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        CHARTS_DIR,
        DATABASE_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    """Safely load a JSON file, returning `default` if missing or invalid."""
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def save_json(path: Path, data: Any) -> None:
    """Write data to a JSON file with readable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def format_category(category: str) -> str:
    """Return display label for a category key."""
    if not category:
        return "Unknown"
    key = str(category).strip().lower()
    return CATEGORY_DISPLAY_NAMES.get(key, key.title())


def category_badge_html(category: str) -> str:
    """Return an HTML pill badge for a category."""
    key = str(category).strip().lower()
    css_cls = CATEGORY_CSS_CLASS.get(key, "cat-politics")
    label = format_category(key)
    return f'<span class="cat-badge {css_cls}">{label}</span>'


def get_or_create_session_id(st_module: Any) -> str:
    """Return a persistent per-browser-tab session identifier in Streamlit."""
    if "newsroom_session_id" not in st_module.session_state:
        st_module.session_state["newsroom_session_id"] = str(uuid.uuid4())[:12]
    return st_module.session_state["newsroom_session_id"]


def safe_set_page_config(st_module: Any, **kwargs: Any) -> None:
    """Configure page metadata safely whether executed standalone or via st.navigation."""
    try:
        st_module.set_page_config(**kwargs)
    except Exception:
        pass


def apply_custom_styles(st_module: Any) -> None:
    """Inject custom newsroom CSS and sidebar branding into a Streamlit page."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st_module.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    with st_module.sidebar:
        st_module.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">NewsClassify AI</div>
                <div class="sidebar-brand-sub">Case Study #28 &bull; Digital Newsroom</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
