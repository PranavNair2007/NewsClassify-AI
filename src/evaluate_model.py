"""Model evaluation script for NewsClassify AI (evaluates on held-out test set)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.database import register_model_version
from src.preprocessing import TextPreprocessor, combine_headline_and_text
from src.utils import (
    CHARTS_DIR,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MISCLASSIFIED_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    TARGET_CATEGORIES,
    TEST_DATA_PATH,
    THRESHOLD_ANALYSIS_PATH,
    format_category,
    load_json,
    save_json,
)


def _infer_misclassification_reason(
    actual_cat: str,
    pred_cat: str,
    confidence: float,
    second_cat: str,
    second_conf: float,
    tokens: List[str],
) -> str:
    """Derive a concise data-grounded explanation for a misclassified article."""
    margin = confidence - second_conf
    if second_cat == actual_cat and margin < 0.15:
        return (
            f"Overlapping topic ({format_category(actual_cat)} vs. {format_category(pred_cat)}); "
            f"actual category ranked 2nd ({second_conf * 100:.1f}%) within {margin * 100:.1f} pp."
        )
    if second_cat == actual_cat:
        return (
            f"Shared vocabulary pulled score toward {format_category(pred_cat)}; "
            f"actual category was runner-up at {second_conf * 100:.1f}%."
        )
    if len(tokens) < 40:
        return (
            f"Short article ({len(tokens)} clean tokens) with cross-section wording "
            f"resembling {format_category(pred_cat)}."
        )
    return (
        f"Cross-domain vocabulary (e.g., {', '.join(tokens[:5])}) matched "
        f"{format_category(pred_cat)} word counts more strongly than {format_category(actual_cat)}."
    )


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: List[str],
    out_path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Render and save a clean confusion matrix heatmap PNG."""
    display_labels = [format_category(c) for c in labels]
    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=180)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        linewidths=0.8,
        linecolor="#E2E8F0",
        cbar_kws={"label": "Article Count"},
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix — Multinomial Naive Bayes", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Category", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def save_supplementary_evaluation_charts() -> None:
    """Generate PNG charts for model comparison and threshold trade-off."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_COMPARISON_PATH.exists():
        comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
        models = comp_df["Model"].tolist()
        f1_vals = [v * 100 for v in comp_df["Validation Macro F1"].tolist()]
        colors = ["#3B82F6" if p == "Yes" else "#64748B" for p in comp_df["Primary Model"].tolist()]
        y_pos = np.arange(len(models))
        bars = ax.barh(y_pos, f1_vals, color=colors, height=0.58)
        for bar, val in zip(bars, f1_vals):
            ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.8, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models, fontsize=9)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Validation Macro F1-Score (%)")
        ax.set_title("Model Comparison on Validation Split (Blue = Primary Case Study Model)", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "model_comparison.png")
        plt.close(fig)

    if THRESHOLD_ANALYSIS_PATH.exists():
        th_df = pd.read_csv(THRESHOLD_ANALYSIS_PATH)
        fig, ax1 = plt.subplots(figsize=(8.2, 4.6), dpi=180)
        x = th_df["auto_threshold"] * 100
        ax1.plot(x, th_df["auto_categorised_pct"], marker="o", color="#3B82F6", linewidth=2.2, label="Auto-Categorised (%)")
        ax1.plot(x, th_df["auto_accuracy_pct"], marker="s", color="#16A34A", linewidth=2.2, label="Auto-Categorised Accuracy (%)")
        ax1.plot(x, th_df["forwarded_to_editors_pct"], marker="^", color="#D97706", linewidth=2.0, linestyle="--", label="Forwarded to Editors (%)")
        ax1.set_xlabel("Confidence Threshold (%)")
        ax1.set_ylabel("Percentage (%)")
        ax1.set_ylim(0, 105)
        ax1.set_title("Automation Coverage vs. Editorial Accuracy Trade-Off (Validation Set)", fontsize=11.5, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="best", frameon=True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "threshold_tradeoff.png")
        plt.close(fig)


def evaluate_saved_model() -> Dict[str, Any]:
    """Run comprehensive test-set evaluation and save all metric artifacts."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run `python -m src.train_model` first.")
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"Test split not found at {TEST_DATA_PATH}. Run `python -m src.train_model` first.")

    pipeline = joblib.load(MODEL_PATH)
    metadata = load_json(METADATA_PATH, default={})
    test_df = pd.read_csv(TEST_DATA_PATH)

    X_test_raw = [combine_headline_and_text(t, b) for t, b in zip(test_df["title"], test_df["text"])]
    y_test = test_df["category"].tolist()
    labels = list(pipeline.named_steps["classifier"].classes_)

    # Batch latency measurement
    t_batch_start = time.perf_counter()
    y_pred = pipeline.predict(X_test_raw)
    probs_matrix = pipeline.predict_proba(X_test_raw)
    batch_total_ms = (time.perf_counter() - t_batch_start) * 1000.0

    # Single-article median/mean latency measurement
    single_latencies: List[float] = []
    for doc in X_test_raw[:50]:
        t0 = time.perf_counter()
        _ = pipeline.predict_proba([doc])
        single_latencies.append((time.perf_counter() - t0) * 1000.0)

    accuracy = float(accuracy_score(y_test, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_rows: List[Dict[str, Any]] = []
    for cat in labels:
        row = report_dict[cat]
        report_rows.append(
            {
                "Category": format_category(cat),
                "category_key": cat,
                "Precision": round(float(row["precision"]), 4),
                "Recall": round(float(row["recall"]), 4),
                "F1-score": round(float(row["f1-score"]), 4),
                "Support": int(row["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(CLASSIFICATION_REPORT_PATH, index=False)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    save_confusion_matrix_plot(cm, labels, CONFUSION_MATRIX_PATH)
    # Also copy to assets/charts for convenience
    save_confusion_matrix_plot(cm, labels, CHARTS_DIR / "confusion_matrix.png")
    save_supplementary_evaluation_charts()

    # Misclassified articles analysis
    preprocessor: TextPreprocessor = pipeline.named_steps["preprocessor"]
    misclassified_rows: List[Dict[str, Any]] = []
    for idx in range(len(test_df)):
        if y_pred[idx] != y_test[idx]:
            probs = probs_matrix[idx]
            order = np.argsort(probs)[::-1]
            top1_idx, top2_idx = int(order[0]), int(order[1])
            top1_cat, top1_conf = labels[top1_idx], float(probs[top1_idx])
            top2_cat, top2_conf = labels[top2_idx], float(probs[top2_idx])
            tokens = preprocessor.transform([X_test_raw[idx]])[0].split()
            reason = _infer_misclassification_reason(
                actual_cat=y_test[idx],
                pred_cat=top1_cat,
                confidence=top1_conf,
                second_cat=top2_cat,
                second_conf=top2_conf,
                tokens=tokens,
            )
            misclassified_rows.append(
                {
                    "article_id": int(test_df.iloc[idx]["article_id"]),
                    "headline": str(test_df.iloc[idx]["title"]),
                    "actual_category": format_category(y_test[idx]),
                    "predicted_category": format_category(top1_cat),
                    "confidence_pct": round(top1_conf * 100.0, 2),
                    "second_category": format_category(top2_cat),
                    "second_confidence_pct": round(top2_conf * 100.0, 2),
                    "possible_reason": reason,
                }
            )

    misclassified_df = pd.DataFrame(misclassified_rows)
    misclassified_df.to_csv(MISCLASSIFIED_PATH, index=False)

    metrics: Dict[str, Any] = {
        "model_version": metadata.get("model_version", "v1.0.0"),
        "test_samples": int(len(test_df)),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "misclassified_count": int(len(misclassified_rows)),
        "latency": {
            "batch_total_ms": round(batch_total_ms, 2),
            "avg_ms_per_article_batch": round(batch_total_ms / len(test_df), 3),
            "single_article_mean_ms": round(float(np.mean(single_latencies)), 3),
            "single_article_p95_ms": round(float(np.percentile(single_latencies, 95)), 3),
        },
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "per_class": report_rows,
    }
    save_json(METRICS_PATH, metrics)

    # Update metadata with final test metrics
    if metadata:
        metadata["test_evaluation"] = {
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "misclassified_count": metrics["misclassified_count"],
        }
        save_json(METADATA_PATH, metadata)

        register_model_version(
            version=metadata.get("model_version", "v1.0.0"),
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            alpha=metadata.get("hyperparameters", {}).get("alpha", 1.0),
            confidence_threshold=metadata.get("confidence_thresholds", {}).get("auto_threshold", 0.80),
            training_samples=metadata.get("split_sizes", {}).get("train", 0),
            feedback_samples_used=0,
            is_active=True,
            notes="Evaluated on held-out 15% stratified test split",
        )

    print(f"Test Accuracy: {metrics['accuracy'] * 100:.2f}% | Macro F1: {metrics['macro_f1'] * 100:.2f}%")
    print(f"Misclassified articles: {metrics['misclassified_count']} / {metrics['test_samples']}")
    print(f"Single-article mean latency: {metrics['latency']['single_article_mean_ms']} ms")
    print(f"Metrics saved to {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    evaluate_saved_model()
