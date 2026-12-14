"""Exploratory Data Analysis (EDA) module and chart generation for NewsClassify AI."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import (
    CATEGORY_COLORS,
    CHARTS_DIR,
    CLEANED_DATA_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_CATEGORIES,
    format_category,
    load_json,
    save_json,
)

EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"


def compute_eda_summary(df: pd.DataFrame, dataset_stats: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Compute comprehensive dataset and vocabulary statistics from the cleaned DataFrame."""
    from src.preprocessing import combine_headline_and_text, preprocess_text

    work = df.copy()
    work["combined_raw"] = [
        combine_headline_and_text(t, b) for t, b in zip(work["title"], work["text"])
    ]
    work["processed_text"] = [preprocess_text(c) for c in work["combined_raw"]]
    work["raw_word_count"] = work["combined_raw"].apply(lambda x: len(str(x).split()))
    work["clean_word_count"] = work["processed_text"].apply(lambda x: len(str(x).split()))
    work["char_count"] = work["combined_raw"].apply(lambda x: len(str(x)))

    cat_counts = work["category"].value_counts().reindex(TARGET_CATEGORIES, fill_value=0)
    total = int(len(work))
    cat_pcts = {k: round((v / total) * 100, 2) if total else 0.0 for k, v in cat_counts.items()}

    # Vocabulary analysis
    raw_vocab = set()
    for text in work["combined_raw"]:
        raw_vocab.update(str(text).lower().split())

    clean_token_counter: Counter[str] = Counter()
    cat_token_counters: Dict[str, Counter[str]] = {c: Counter() for c in TARGET_CATEGORIES}
    for cat, proc in zip(work["category"], work["processed_text"]):
        tokens = proc.split()
        clean_token_counter.update(tokens)
        if cat in cat_token_counters:
            cat_token_counters[cat].update(tokens)

    # Category word statistics
    cat_word_stats = {}
    for cat in TARGET_CATEGORIES:
        sub = work[work["category"] == cat]
        cat_word_stats[cat] = {
            "count": int(len(sub)),
            "pct": cat_pcts[cat],
            "avg_raw_words": round(float(sub["raw_word_count"].mean()), 2) if len(sub) else 0.0,
            "median_raw_words": round(float(sub["raw_word_count"].median()), 2) if len(sub) else 0.0,
            "avg_clean_words": round(float(sub["clean_word_count"].mean()), 2) if len(sub) else 0.0,
            "avg_chars": round(float(sub["char_count"].mean()), 2) if len(sub) else 0.0,
            "vocab_size": int(len(cat_token_counters[cat])),
            "top_15_words": [
                {"word": w, "count": int(c)} for w, c in cat_token_counters[cat].most_common(15)
            ],
        }

    # Imbalance ratio
    min_cat = int(cat_counts.min()) if len(cat_counts) else 0
    max_cat = int(cat_counts.max()) if len(cat_counts) else 0
    imbalance_ratio = round(max_cat / min_cat, 2) if min_cat > 0 else 0.0

    summary: Dict[str, Any] = {
        "total_articles": total,
        "num_categories": len(TARGET_CATEGORIES),
        "category_counts": {k: int(v) for k, v in cat_counts.items()},
        "category_percentages": cat_pcts,
        "imbalance_ratio": imbalance_ratio,
        "is_reasonably_balanced": imbalance_ratio <= 1.5,
        "raw_vocabulary_size": int(len(raw_vocab)),
        "clean_vocabulary_size": int(len(clean_token_counter)),
        "total_clean_tokens": int(sum(clean_token_counter.values())),
        "avg_raw_words_overall": round(float(work["raw_word_count"].mean()), 2) if total else 0.0,
        "avg_clean_words_overall": round(float(work["clean_word_count"].mean()), 2) if total else 0.0,
        "min_raw_words": int(work["raw_word_count"].min()) if total else 0,
        "max_raw_words": int(work["raw_word_count"].max()) if total else 0,
        "top_20_overall_words": [
            {"word": w, "count": int(c)} for w, c in clean_token_counter.most_common(20)
        ],
        "category_stats": cat_word_stats,
        "dataset_cleaning_stats": dataset_stats or {},
    }
    return summary


def prepare_article_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame augmented with raw/clean word counts and char lengths."""
    from src.preprocessing import combine_headline_and_text, preprocess_text

    work = df.copy()
    work["combined_raw"] = [
        combine_headline_and_text(t, b) for t, b in zip(work["title"], work["text"])
    ]
    work["processed_text"] = [preprocess_text(c) for c in work["combined_raw"]]
    work["raw_word_count"] = work["combined_raw"].apply(lambda x: len(str(x).split()))
    work["clean_word_count"] = work["processed_text"].apply(lambda x: len(str(x).split()))
    work["char_count"] = work["combined_raw"].apply(lambda x: len(str(x)))
    work["category_label"] = work["category"].apply(format_category)
    return work


# -------------------- Interactive Plotly Builders --------------------

def plotly_category_distribution(summary: Dict[str, Any]) -> go.Figure:
    """Build interactive bar + percentage chart of category distribution."""
    cats = TARGET_CATEGORIES
    labels = [format_category(c) for c in cats]
    counts = [summary["category_counts"].get(c, 0) for c in cats]
    pcts = [summary["category_percentages"].get(c, 0.0) for c in cats]
    colors = [CATEGORY_COLORS[c] for c in cats]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=colors,
            text=[f"{cnt} ({pct:.1f}%)" for cnt, pct in zip(counts, pcts)],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Articles: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Article Count & Share by News Category",
        xaxis_title="Category",
        yaxis_title="Number of Articles",
        yaxis=dict(range=[0, max(counts) * 1.18 if counts else 10]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        margin=dict(t=55, b=40, l=50, r=25),
        height=390,
    )
    return fig


def plotly_word_count_distribution(metrics_df: pd.DataFrame) -> go.Figure:
    """Build interactive histogram of article word counts by category."""
    fig = px.histogram(
        metrics_df,
        x="raw_word_count",
        color="category_label",
        nbins=45,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map={format_category(k): v for k, v in CATEGORY_COLORS.items()},
        labels={"raw_word_count": "Raw Word Count", "category_label": "Category"},
        title="Article Length Distribution (Word Count)",
    )
    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        yaxis_title="Article Frequency",
        legend_title="Category",
        margin=dict(t=55, b=40, l=50, r=25),
        height=390,
    )
    return fig


def plotly_avg_word_count_by_category(summary: Dict[str, Any]) -> go.Figure:
    """Build grouped bar chart comparing raw vs cleaned average word counts per category."""
    cats = TARGET_CATEGORIES
    labels = [format_category(c) for c in cats]
    raw_avg = [summary["category_stats"][c]["avg_raw_words"] for c in cats]
    clean_avg = [summary["category_stats"][c]["avg_clean_words"] for c in cats]

    fig = go.Figure(
        data=[
            go.Bar(name="Raw Words (avg)", x=labels, y=raw_avg, marker_color="#1E293B", text=[f"{v:.0f}" for v in raw_avg], textposition="outside"),
            go.Bar(name="After Stop-Word Removal (avg)", x=labels, y=clean_avg, marker_color="#3B82F6", text=[f"{v:.0f}" for v in clean_avg], textposition="outside"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Average Article Word Count by Category (Raw vs. Preprocessed)",
        xaxis_title="Category",
        yaxis_title="Average Word Count",
        yaxis=dict(range=[0, max(raw_avg) * 1.2 if raw_avg else 100]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        margin=dict(t=55, b=40, l=50, r=25),
        height=390,
    )
    return fig


def plotly_top_words(words_list: List[Dict[str, Any]], title: str, color: str = "#3B82F6") -> go.Figure:
    """Build horizontal bar chart of top frequent words."""
    if not words_list:
        return go.Figure()
    words = [item["word"] for item in reversed(words_list)]
    counts = [item["count"] for item in reversed(words_list)]
    fig = go.Figure(
        go.Bar(
            x=counts,
            y=words,
            orientation="h",
            marker_color=color,
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Frequency",
        yaxis_title="",
        xaxis=dict(range=[0, max(counts) * 1.18 if counts else 10]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        margin=dict(t=50, b=35, l=95, r=30),
        height=430,
    )
    return fig


# -------------------- Static Matplotlib PNG Generators --------------------

def generate_static_eda_charts(
    df: pd.DataFrame,
    summary: Dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
) -> List[Path]:
    """Save publication-grade EDA PNG charts for reports and slides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    charts_dir.mkdir(parents=True, exist_ok=True)
    generated_files: List[Path] = []
    metrics_df = prepare_article_metrics_df(df)

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "text.color": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "font.size": 10,
        }
    )

    # 1. Category distribution bar + percentage
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
    cats = TARGET_CATEGORIES
    labels = [format_category(c) for c in cats]
    counts = [summary["category_counts"][c] for c in cats]
    pcts = [summary["category_percentages"][c] for c in cats]
    colors = [CATEGORY_COLORS[c] for c in cats]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="#0F172A", linewidth=0.5)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("BBC News Dataset — Category Distribution (4 Target Sections)", fontsize=12.5, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Articles")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    out_path = charts_dir / "category_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    generated_files.append(out_path)

    # 2. Article length distribution & average word count by category
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    for cat in cats:
        sub = metrics_df[metrics_df["category"] == cat]["raw_word_count"]
        axes[0].hist(sub.clip(upper=1200), bins=30, alpha=0.45, label=format_category(cat), color=CATEGORY_COLORS[cat])
    axes[0].set_title("Article Word Count Distribution (Capped at 1,200)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    x = np.arange(len(cats))
    width = 0.35
    raw_avg = [summary["category_stats"][c]["avg_raw_words"] for c in cats]
    clean_avg = [summary["category_stats"][c]["avg_clean_words"] for c in cats]
    b1 = axes[1].bar(x - width / 2, raw_avg, width, label="Raw Words", color="#1E293B")
    b2 = axes[1].bar(x + width / 2, clean_avg, width, label="Cleaned Words", color="#3B82F6")
    for b in list(b1) + list(b2):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Average Word Count by Category", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Average Words")
    axes[1].set_ylim(0, max(raw_avg) * 1.18)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    out_path = charts_dir / "article_length_analysis.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    generated_files.append(out_path)

    # 3. Top 15 overall frequent words
    top_overall = summary["top_20_overall_words"][:15]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180)
    words = [item["word"] for item in reversed(top_overall)]
    freqs = [item["count"] for item in reversed(top_overall)]
    bars = ax.barh(words, freqs, color="#3B82F6", height=0.65)
    for bar, f in zip(bars, freqs):
        ax.text(f + max(freqs) * 0.015, bar.get_y() + bar.get_height() / 2, str(f), va="center", fontsize=8.5)
    ax.set_title("Top 15 Most Frequent Words Across All Categories (After Stop-Word Removal)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Total Occurrences")
    ax.set_xlim(0, max(freqs) * 1.14)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    out_path = charts_dir / "top_words_overall.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    generated_files.append(out_path)

    # 4. Top 15 words per category (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)
    for ax, cat in zip(axes.flat, cats):
        top_cat = summary["category_stats"][cat]["top_15_words"]
        w_list = [i["word"] for i in reversed(top_cat)]
        c_list = [i["count"] for i in reversed(top_cat)]
        ax.barh(w_list, c_list, color=CATEGORY_COLORS[cat], height=0.68)
        for idx, val in enumerate(c_list):
            ax.text(val + max(c_list) * 0.015, idx, str(val), va="center", fontsize=8)
        ax.set_title(f"{format_category(cat)} — Top 15 Words", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(c_list) * 1.15 if c_list else 10)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Category-Wise Top 15 Preprocessed Words", fontsize=13.5, fontweight="bold", y=0.99)
    out_path = charts_dir / "top_words_by_category.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)
    generated_files.append(out_path)

    # 5. Word clouds for each category (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    for ax, cat in zip(axes.flat, cats):
        cat_texts = " ".join(metrics_df[metrics_df["category"] == cat]["processed_text"].tolist())
        if cat_texts.strip():
            wc = WordCloud(
                width=600,
                height=380,
                background_color="white",
                colormap="viridis" if cat != "business" else "cividis",
                max_words=80,
                random_state=42,
            ).generate(cat_texts)
            ax.imshow(wc, interpolation="bilinear")
        ax.set_title(f"{format_category(cat)} Word Cloud", fontsize=11.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Category Word Clouds (Preprocessed Vocabulary)", fontsize=13.5, fontweight="bold", y=0.98)
    out_path = charts_dir / "category_wordclouds.png"
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    generated_files.append(out_path)

    # 6. Data cleaning & deduplication pipeline summary chart
    ds_stats = summary.get("dataset_cleaning_stats", {})
    if ds_stats:
        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=180)
        stages = [
            "Raw BBC Total\n(5 sections)",
            "Excluded Tech\nSection",
            "Removed Invalid /\nDuplicates",
            "Final Cleaned\nDataset (4 sections)",
        ]
        raw_tot = ds_stats.get("raw_total_articles", 0)
        excl_tech = ds_stats.get("excluded_other_categories", 0)
        removed_dups = ds_stats.get("removed_missing_or_invalid", 0) + ds_stats.get("removed_exact_duplicates", 0) + ds_stats.get("removed_near_duplicates", 0)
        cleaned_tot = ds_stats.get("cleaned_total_articles", summary["total_articles"])
        vals = [raw_tot, excl_tech, removed_dups, cleaned_tot]
        bar_colors = ["#1E293B", "#94A3B8", "#D97706", "#16A34A"]
        bars = ax.bar(stages, vals, color=bar_colors, width=0.52)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + max(vals) * 0.02, str(val), ha="center", va="bottom", fontweight="bold")
        ax.set_title("Dataset Filtering, Missing-Value & Deduplication Summary", fontsize=12, fontweight="bold")
        ax.set_ylabel("Article Count")
        ax.set_ylim(0, max(vals) * 1.18 if vals else 100)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        out_path = charts_dir / "dataset_cleaning_summary.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        generated_files.append(out_path)

    return generated_files


def run_eda() -> Dict[str, Any]:
    """Execute full EDA pipeline on the cleaned dataset and save artifacts."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_DATA_PATH}. Run `python -m src.download_data` first."
        )
    df = pd.read_csv(CLEANED_DATA_PATH)
    dataset_stats = load_json(PROCESSED_DATA_DIR / "dataset_stats.json", default={})
    summary = compute_eda_summary(df, dataset_stats=dataset_stats)
    save_json(EDA_SUMMARY_PATH, summary)
    charts = generate_static_eda_charts(df, summary)
    print(f"EDA summary saved to {EDA_SUMMARY_PATH}")
    print(f"Generated {len(charts)} EDA charts in {CHARTS_DIR}")
    return summary


if __name__ == "__main__":
    run_eda()
