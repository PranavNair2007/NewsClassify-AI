"""Controlled retraining script incorporating verified editorial feedback.

Usage:
    python -m src.retrain_model              # Evaluate candidate without overwriting production model
    python -m src.retrain_model --approve    # Promote candidate to active model version if approved
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.database import (
    get_verified_feedback,
    mark_feedback_used,
    register_model_version,
)
from src.preprocessing import TextPreprocessor, combine_headline_and_text
from src.utils import (
    FEEDBACK_DIR,
    METADATA_PATH,
    MODEL_PATH,
    TARGET_CATEGORIES,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    load_json,
    save_json,
)


def _bump_minor_version(version: str) -> str:
    cleaned = version.lstrip("v")
    parts = cleaned.split(".")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return f"v{parts[0]}.{int(parts[1]) + 1}.0"
    return f"v1.{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}.0"


def run_controlled_retraining(approve: bool = False) -> Dict[str, Any]:
    """Retrain a candidate model using verified feedback and compare against active model."""
    if not TRAIN_DATA_PATH.exists() or not TEST_DATA_PATH.exists():
        raise FileNotFoundError("Training/testing splits missing. Run `python -m src.train_model` first.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Active model missing. Run `python -m src.train_model` first.")

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    current_pipeline: Pipeline = joblib.load(MODEL_PATH)
    metadata: Dict[str, Any] = load_json(METADATA_PATH, default={})

    feedback_rows = get_verified_feedback(unused_only=True)
    if not feedback_rows:
        print("No unused verified editorial feedback available. Active model unchanged.")
        return {"status": "no_feedback", "feedback_count": 0}

    # Validate feedback strictly before merging
    valid_rows: List[Dict[str, Any]] = []
    valid_ids: List[int] = []
    existing_norm = {
        combine_headline_and_text(t, b).lower().strip()
        for t, b in zip(train_df["title"], train_df["text"])
    }

    for row in feedback_rows:
        cat = str(row["verified_category"]).strip().lower()
        combined = combine_headline_and_text(row["headline"], row["article_text"]).strip()
        if cat not in TARGET_CATEGORIES:
            continue
        if len(combined) < 20:
            continue
        if combined.lower() in existing_norm:
            continue
        existing_norm.add(combined.lower())
        valid_rows.append(
            {
                "article_id": f"FB-{row['id']}",
                "title": row["headline"],
                "text": row["article_text"],
                "category": cat,
            }
        )
        valid_ids.append(int(row["id"]))

    if not valid_rows:
        print("All pending feedback entries were duplicates or invalid after validation.")
        return {"status": "no_valid_feedback", "feedback_count": 0}

    fb_df = pd.DataFrame(valid_rows)
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    fb_df.to_csv(FEEDBACK_DIR / "verified_feedback_snapshot.csv", index=False)

    augmented_train_df = pd.concat([train_df, fb_df], ignore_index=True)

    X_aug = [combine_headline_and_text(t, b) for t, b in zip(augmented_train_df["title"], augmented_train_df["text"])]
    y_aug = augmented_train_df["category"]
    X_test = [combine_headline_and_text(t, b) for t, b in zip(test_df["title"], test_df["text"])]
    y_test = test_df["category"]

    hp = metadata.get("hyperparameters", {})
    alpha = float(hp.get("alpha", 1.0))
    ngram_range = tuple(hp.get("ngram_range", [1, 1]))
    min_df = int(hp.get("min_df", 2))
    max_df = float(hp.get("max_df", 0.90))
    max_features = hp.get("max_features", 10000)

    candidate_pipeline = Pipeline(
        [
            ("preprocessor", TextPreprocessor(remove_stopwords=True, min_token_length=2)),
            (
                "vectorizer",
                CountVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=max_df,
                    max_features=max_features,
                ),
            ),
            ("classifier", MultinomialNB(alpha=alpha)),
        ]
    )
    candidate_pipeline.fit(X_aug, y_aug)

    cur_preds = current_pipeline.predict(X_test)
    cand_preds = candidate_pipeline.predict(X_test)

    cur_acc = float(accuracy_score(y_test, cur_preds))
    cur_f1 = float(f1_score(y_test, cur_preds, average="macro"))
    cand_acc = float(accuracy_score(y_test, cand_preds))
    cand_f1 = float(f1_score(y_test, cand_preds, average="macro"))

    print(f"Verified feedback candidates: {len(valid_rows)}")
    print(f"Current Model   -> Accuracy: {cur_acc:.4f}, Macro F1: {cur_f1:.4f}")
    print(f"Candidate Model -> Accuracy: {cand_acc:.4f}, Macro F1: {cand_f1:.4f}")

    result: Dict[str, Any] = {
        "status": "evaluated",
        "feedback_count": len(valid_rows),
        "current_accuracy": round(cur_acc, 4),
        "current_macro_f1": round(cur_f1, 4),
        "candidate_accuracy": round(cand_acc, 4),
        "candidate_macro_f1": round(cand_f1, 4),
        "approved": False,
    }

    if approve:
        if cand_f1 + 1e-6 < cur_f1:
            print("Candidate Macro F1 regressed relative to current model. Promotion blocked.")
            result["status"] = "blocked_regression"
            return result

        new_version = _bump_minor_version(metadata.get("model_version", "v1.0.0"))
        joblib.dump(candidate_pipeline, MODEL_PATH)

        metadata["model_version"] = new_version
        metadata["training_date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        metadata["split_sizes"]["train"] = int(len(augmented_train_df))
        metadata["hyperparameters"]["vocabulary_size"] = int(
            len(candidate_pipeline.named_steps["vectorizer"].vocabulary_)
        )
        metadata["test_evaluation"]["accuracy"] = round(cand_acc, 4)
        metadata["test_evaluation"]["macro_f1"] = round(cand_f1, 4)
        save_json(METADATA_PATH, metadata)

        mark_feedback_used(valid_ids)
        register_model_version(
            version=new_version,
            accuracy=cand_acc,
            macro_f1=cand_f1,
            alpha=alpha,
            confidence_threshold=metadata.get("confidence_thresholds", {}).get("auto_threshold", 0.80),
            training_samples=len(augmented_train_df),
            feedback_samples_used=len(valid_rows),
            is_active=True,
            notes=f"Approved retrain incorporating {len(valid_rows)} verified editorial articles",
        )
        result["status"] = "promoted"
        result["approved"] = True
        result["new_version"] = new_version
        print(f"Approved and promoted model version {new_version}")
    else:
        print("Dry-run evaluation complete. Re-run with `--approve` to promote candidate version.")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled retraining with verified editorial feedback.")
    parser.add_argument("--approve", action="store_true", help="Promote candidate model if evaluation passes.")
    args = parser.parse_args()
    run_controlled_retraining(approve=args.approve)


if __name__ == "__main__":
    main()
