"""Model training, validation tuning, baseline comparison, and serialization."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.confidence import DEFAULT_MARGIN_THRESHOLD, evaluate_prediction_confidence
from src.database import register_model_version
from src.preprocessing import TextPreprocessor, combine_headline_and_text
from src.utils import (
    CLEANED_DATA_PATH,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    TARGET_CATEGORIES,
    TEST_DATA_PATH,
    THRESHOLD_ANALYSIS_PATH,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    ensure_directories,
    save_json,
)

MODEL_VERSION = "v1.0.0"
RANDOM_STATE = 42


def create_stratified_splits(
    df: pd.DataFrame, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible 70% train / 15% validation / 15% test stratified splits."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=random_state,
        stratify=df["category"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df["category"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_training_texts(df: pd.DataFrame) -> List[str]:
    """Combine title and body into raw input documents."""
    return [combine_headline_and_text(t, b) for t, b in zip(df["title"], df["text"])]


def evaluate_vectorizer_configs(
    X_train_proc: List[str],
    y_train: pd.Series,
    X_val_proc: List[str],
    y_val: pd.Series,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate CountVectorizer hyperparameters and compare BoW vs TF-IDF on validation data."""
    candidates = [
        {"name": "BoW Unigram (min_df=2, max_df=0.90, max_feat=10000)", "type": "bow", "ngram_range": (1, 1), "min_df": 2, "max_df": 0.90, "max_features": 10000},
        {"name": "BoW Unigram (min_df=2, max_df=0.95, max_feat=None)", "type": "bow", "ngram_range": (1, 1), "min_df": 2, "max_df": 0.95, "max_features": None},
        {"name": "BoW Unigram (min_df=3, max_df=0.85, max_feat=8000)", "type": "bow", "ngram_range": (1, 1), "min_df": 3, "max_df": 0.85, "max_features": 8000},
        {"name": "BoW Unigram+Bigram (min_df=2, max_df=0.90, max_feat=15000)", "type": "bow", "ngram_range": (1, 2), "min_df": 2, "max_df": 0.90, "max_features": 15000},
        {"name": "TF-IDF Unigram (min_df=2, max_df=0.90, max_feat=10000)", "type": "tfidf", "ngram_range": (1, 1), "min_df": 2, "max_df": 0.90, "max_features": 10000},
    ]

    results: List[Dict[str, Any]] = []
    best_bow_cfg: Dict[str, Any] = candidates[0]
    best_bow_score = -1.0

    for cfg in candidates:
        vec_cls = CountVectorizer if cfg["type"] == "bow" else TfidfVectorizer
        vec = vec_cls(
            ngram_range=cfg["ngram_range"],
            min_df=cfg["min_df"],
            max_df=cfg["max_df"],
            max_features=cfg["max_features"],
        )
        X_tr = vec.fit_transform(X_train_proc)
        X_va = vec.transform(X_val_proc)

        clf = MultinomialNB(alpha=1.0)
        clf.fit(X_tr, y_train)
        preds = clf.predict(X_va)

        acc = float(accuracy_score(y_val, preds))
        mf1 = float(f1_score(y_val, preds, average="macro"))
        vocab_sz = int(len(vec.vocabulary_))

        row = {
            "config_name": cfg["name"],
            "vectorizer_type": cfg["type"].upper(),
            "ngram_range": str(cfg["ngram_range"]),
            "min_df": cfg["min_df"],
            "max_df": cfg["max_df"],
            "max_features": cfg["max_features"] if cfg["max_features"] else "Unlimited",
            "vocabulary_size": vocab_sz,
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(mf1, 4),
        }
        results.append(row)

        if cfg["type"] == "bow" and (mf1, acc) > (best_bow_score, -1.0):
            best_bow_score = mf1
            best_bow_cfg = cfg

    return best_bow_cfg, results


def evaluate_alpha_values(
    X_train_vec: Any,
    y_train: pd.Series,
    X_val_vec: Any,
    y_val: pd.Series,
    alphas: List[float] = [0.1, 0.5, 1.0, 2.0],
) -> Tuple[float, List[Dict[str, Any]]]:
    """Tune Laplace smoothing parameter alpha on validation data."""
    rows: List[Dict[str, Any]] = []
    best_alpha = 1.0
    best_score = -1.0

    for alpha in alphas:
        clf = MultinomialNB(alpha=alpha)
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_val_vec)
        acc = float(accuracy_score(y_val, preds))
        mf1 = float(f1_score(y_val, preds, average="macro"))
        rows.append(
            {
                "alpha": alpha,
                "val_accuracy": round(acc, 4),
                "val_macro_f1": round(mf1, 4),
            }
        )
        # Prefer higher macro F1; break ties in favor of alpha=1.0 baseline
        if mf1 > best_score or (np.isclose(mf1, best_score) and alpha == 1.0):
            best_score = mf1
            best_alpha = alpha

    return best_alpha, rows


def run_model_comparison(
    X_train_vec: Any,
    y_train: pd.Series,
    X_val_vec: Any,
    y_val: pd.Series,
    best_alpha: float,
) -> pd.DataFrame:
    """Compare Multinomial Naive Bayes against classical ML text baselines on validation data."""
    models = {
        f"Multinomial Naive Bayes (alpha={best_alpha})": MultinomialNB(alpha=best_alpha),
        "Multinomial Naive Bayes (baseline alpha=1.0)": MultinomialNB(alpha=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Linear SVM (Calibrated)": CalibratedClassifierCV(
            LinearSVC(random_state=RANDOM_STATE), cv=3
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=30),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    records: List[Dict[str, Any]] = []
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train_vec, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = clf.predict(X_val_vec)
        pred_ms = (time.perf_counter() - t1) * 1000.0

        records.append(
            {
                "Model": name,
                "Validation Accuracy": round(float(accuracy_score(y_val, preds)), 4),
                "Validation Macro F1": round(float(f1_score(y_val, preds, average="macro")), 4),
                "Validation Weighted F1": round(float(f1_score(y_val, preds, average="weighted")), 4),
                "Training Time (ms)": round(train_ms, 2),
                "Batch Inference Time (ms)": round(pred_ms, 2),
                "Primary Model": "Yes" if name == f"Multinomial Naive Bayes (alpha={best_alpha})" else "Comparison",
            }
        )

    return pd.DataFrame(records)


def analyze_confidence_thresholds(
    pipeline: Pipeline,
    val_df: pd.DataFrame,
    thresholds: List[float] = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
) -> Tuple[float, pd.DataFrame, Dict[str, Any]]:
    """Evaluate editorial confidence thresholds and calibration on validation set."""
    raw_texts = build_training_texts(val_df)
    y_val = val_df["category"].tolist()

    preprocessor: TextPreprocessor = pipeline.named_steps["preprocessor"]
    vectorizer: CountVectorizer = pipeline.named_steps["vectorizer"]
    classifier: MultinomialNB = pipeline.named_steps["classifier"]

    proc_texts = preprocessor.transform(raw_texts)
    X_val_vec = vectorizer.transform(proc_texts)
    probs_matrix = classifier.predict_proba(X_val_vec)
    classes = list(classifier.classes_)
    vocab = vectorizer.vocabulary_

    rows: List[Dict[str, Any]] = []
    total = len(y_val)

    for thresh in thresholds:
        auto_correct = 0
        auto_total = 0
        auto_errors = 0
        review_total = 0

        for idx in range(total):
            prob_dict = {c: float(probs_matrix[idx, j]) for j, c in enumerate(classes)}
            tokens = proc_texts[idx].split()
            rec_tokens = sum(1 for t in tokens if t in vocab)
            decision = evaluate_prediction_confidence(
                probabilities=prob_dict,
                recognized_tokens=rec_tokens,
                total_tokens=len(tokens),
                auto_threshold=thresh,
                margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            )
            if decision["needs_review"]:
                review_total += 1
            else:
                auto_total += 1
                if decision["predicted_category"] == y_val[idx]:
                    auto_correct += 1
                else:
                    auto_errors += 1

        auto_pct = (auto_total / total * 100.0) if total else 0.0
        review_pct = (review_total / total * 100.0) if total else 0.0
        auto_acc = (auto_correct / auto_total * 100.0) if auto_total else 0.0
        rows.append(
            {
                "auto_threshold": thresh,
                "auto_categorised_count": auto_total,
                "auto_categorised_pct": round(auto_pct, 2),
                "auto_accuracy_pct": round(auto_acc, 2),
                "auto_errors_count": auto_errors,
                "forwarded_to_editors_count": review_total,
                "forwarded_to_editors_pct": round(review_pct, 2),
            }
        )

    # Multi-class Brier score on validation probabilities (calibration measure)
    brier_scores = []
    for j, c in enumerate(classes):
        y_bin = np.array([1 if y == c else 0 for y in y_val])
        brier_scores.append(float(brier_score_loss(y_bin, probs_matrix[:, j])))
    mean_brier = round(float(np.mean(brier_scores)), 4)

    # Select threshold: highest coverage that keeps auto accuracy >= 98% (or fallback 0.80)
    eligible = [r for r in rows if r["auto_accuracy_pct"] >= 98.0 and r["auto_categorised_pct"] >= 50.0]
    if eligible:
        # Prefer 0.80 if it satisfies >=98% auto accuracy, else smallest threshold satisfying it
        t80 = [r for r in eligible if r["auto_threshold"] == 0.80]
        selected = t80[0]["auto_threshold"] if t80 else eligible[0]["auto_threshold"]
    else:
        selected = 0.80

    calibration_info = {
        "mean_multiclass_brier_score": mean_brier,
        "selected_auto_threshold": selected,
        "selected_uncertain_threshold": 0.60,
        "selected_margin_threshold": DEFAULT_MARGIN_THRESHOLD,
        "note": (
            "Multinomial Naive Bayes independence assumption can produce extreme probabilities "
            "close to 0 or 1; probabilities are treated as confidence scores rather than calibrated frequencies."
        ),
    }
    return float(selected), pd.DataFrame(rows), calibration_info


def train_and_save_model() -> Dict[str, Any]:
    """Execute full reproducible training, validation, and model persistence pipeline."""
    ensure_directories()
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_DATA_PATH}. Run `python -m src.download_data` first."
        )

    df = pd.read_csv(CLEANED_DATA_PATH)
    train_df, val_df, test_df = create_stratified_splits(df, random_state=RANDOM_STATE)

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    val_df.to_csv(VAL_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    preprocessor = TextPreprocessor(remove_stopwords=True, min_token_length=2)
    X_train_raw = build_training_texts(train_df)
    X_val_raw = build_training_texts(val_df)

    X_train_proc = preprocessor.transform(X_train_raw)
    X_val_proc = preprocessor.transform(X_val_raw)
    y_train = train_df["category"]
    y_val = val_df["category"]

    # 1. Tune CountVectorizer settings & compare BoW vs TF-IDF on validation data
    best_vec_cfg, vec_experiments = evaluate_vectorizer_configs(
        X_train_proc, y_train, X_val_proc, y_val
    )

    vectorizer = CountVectorizer(
        ngram_range=best_vec_cfg["ngram_range"],
        min_df=best_vec_cfg["min_df"],
        max_df=best_vec_cfg["max_df"],
        max_features=best_vec_cfg["max_features"],
    )
    X_train_vec = vectorizer.fit_transform(X_train_proc)
    X_val_vec = vectorizer.transform(X_val_proc)

    # 2. Tune Laplace smoothing alpha on validation data
    best_alpha, alpha_experiments = evaluate_alpha_values(
        X_train_vec, y_train, X_val_vec, y_val, alphas=[0.1, 0.5, 1.0, 2.0]
    )

    # 3. Compare MultinomialNB with alternative classifiers
    comparison_df = run_model_comparison(
        X_train_vec, y_train, X_val_vec, y_val, best_alpha=best_alpha
    )
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    # 4. Build and fit the final Pipeline on training data ONLY
    final_pipeline = Pipeline(
        [
            ("preprocessor", TextPreprocessor(remove_stopwords=True, min_token_length=2)),
            (
                "vectorizer",
                CountVectorizer(
                    ngram_range=best_vec_cfg["ngram_range"],
                    min_df=best_vec_cfg["min_df"],
                    max_df=best_vec_cfg["max_df"],
                    max_features=best_vec_cfg["max_features"],
                ),
            ),
            ("classifier", MultinomialNB(alpha=best_alpha)),
        ]
    )
    final_pipeline.fit(X_train_raw, y_train)

    # 5. Threshold & calibration analysis on validation data
    selected_threshold, thresh_df, calibration_info = analyze_confidence_thresholds(
        final_pipeline, val_df
    )
    thresh_df.to_csv(THRESHOLD_ANALYSIS_PATH, index=False)

    # Compute validation metrics for metadata
    val_preds = final_pipeline.predict(X_val_raw)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_macro_f1 = float(f1_score(y_val, val_preds, average="macro"))

    # Persist pipeline
    joblib.dump(final_pipeline, MODEL_PATH)

    trained_vocab = final_pipeline.named_steps["vectorizer"].vocabulary_
    clf_fitted: MultinomialNB = final_pipeline.named_steps["classifier"]

    metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "training_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "algorithm": "Multinomial Naive Bayes (MultinomialNB)",
        "vectorizer": "CountVectorizer (Bag of Words)",
        "categories": list(clf_fitted.classes_),
        "random_state": RANDOM_STATE,
        "split_sizes": {
            "total": int(len(df)),
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "hyperparameters": {
            "alpha": best_alpha,
            "ngram_range": list(best_vec_cfg["ngram_range"]),
            "min_df": best_vec_cfg["min_df"],
            "max_df": best_vec_cfg["max_df"],
            "max_features": best_vec_cfg["max_features"],
            "vocabulary_size": int(len(trained_vocab)),
        },
        "confidence_thresholds": {
            "auto_threshold": selected_threshold,
            "uncertain_threshold": 0.60,
            "margin_threshold": DEFAULT_MARGIN_THRESHOLD,
            "min_recognized_tokens": 2,
        },
        "validation_summary": {
            "accuracy": round(val_acc, 4),
            "macro_f1": round(val_macro_f1, 4),
            "calibration": calibration_info,
        },
        "vectorizer_experiments": vec_experiments,
        "alpha_experiments": alpha_experiments,
    }
    save_json(METADATA_PATH, metadata)

    # Register initial version in SQLite (test metrics will be updated by evaluate_model.py)
    register_model_version(
        version=MODEL_VERSION,
        accuracy=val_acc,
        macro_f1=val_macro_f1,
        alpha=best_alpha,
        confidence_threshold=selected_threshold,
        training_samples=len(train_df),
        feedback_samples_used=0,
        is_active=True,
        notes="Initial BBC News 4-category MultinomialNB pipeline",
    )

    print(f"Trained pipeline saved to {MODEL_PATH}")
    print(f"Selected vectorizer config: {best_vec_cfg['name']}")
    print(f"Selected Laplace alpha: {best_alpha}")
    print(f"Selected auto-categorisation confidence threshold: {selected_threshold}")
    print(f"Validation Accuracy: {val_acc:.4f} | Validation Macro F1: {val_macro_f1:.4f}")
    return metadata


if __name__ == "__main__":
    train_and_save_model()
