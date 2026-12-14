"""Dataset collection, validation, cleaning, and deduplication for NewsClassify AI.

Primary Source:
    BBC News Full-Text Dataset (D. Greene and P. Cunningham, 2006)
    URL: http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip
    Reference: "Practical Solutions to the Problem of Diagonal Dominance in Kernel
    Document Clustering", Proc. ICML 2006.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import combine_headline_and_text
from src.utils import (
    CLEANED_DATA_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    SAMPLE_ARTICLES_PATH,
    TARGET_CATEGORIES,
    ensure_directories,
    save_json,
)

BBC_DATASET_URL = "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip"
BBC_FOLDER_TO_CATEGORY = {
    "business": "business",
    "entertainment": "entertainment",
    "politics": "politics",
    "sport": "sports",
    "sports": "sports",
    "tech": "tech",
}

DATASET_STATS_PATH = PROCESSED_DATA_DIR / "dataset_stats.json"


def download_bbc_zip(dest_zip_path: Path, timeout: int = 30) -> Path:
    """Download the official BBC News dataset archive."""
    dest_zip_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(BBC_DATASET_URL, timeout=timeout, stream=True)
    response.raise_for_status()
    with dest_zip_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    return dest_zip_path


def parse_bbc_zip(zip_path: Path) -> Tuple[pd.DataFrame, str]:
    """Extract articles and README text from the BBC fulltext zip archive."""
    records: List[Dict[str, object]] = []
    readme_text = ""

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            lower_name = name.lower()
            if lower_name.endswith("readme.txt"):
                readme_text = zf.read(name).decode("utf-8", errors="replace")
                continue
            if not lower_name.endswith(".txt"):
                continue
            parts = Path(name).parts
            folder = next((p.lower() for p in parts[:-1] if p.lower() in BBC_FOLDER_TO_CATEGORY), None)
            if folder is None:
                continue

            raw_bytes = zf.read(name)
            # BBC dataset files use latin-1 / utf-8 encoding
            try:
                content = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                content = raw_bytes.decode("latin-1", errors="replace")

            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            if not lines:
                continue
            title = lines[0]
            body = " ".join(lines[1:]).strip() if len(lines) > 1 else ""
            records.append(
                {
                    "title": title,
                    "text": body,
                    "category": BBC_FOLDER_TO_CATEGORY[folder],
                }
            )

    df = pd.DataFrame(records)
    df.insert(0, "article_id", range(1, len(df) + 1))
    return df, readme_text


def import_custom_csv(csv_path: Path) -> pd.DataFrame:
    """Import and normalize a user-supplied CSV dataset to standard schema."""
    df = pd.read_csv(csv_path)
    col_map = {c.lower().strip(): c for c in df.columns}
    required = ["title", "text", "category"]
    for req in required:
        if req not in col_map:
            raise ValueError(f"Imported CSV must contain column '{req}'. Found: {list(df.columns)}")

    norm_df = pd.DataFrame(
        {
            "article_id": df[col_map["article_id"]] if "article_id" in col_map else range(1, len(df) + 1),
            "title": df[col_map["title"]].astype(str),
            "text": df[col_map["text"]].astype(str),
            "category": df[col_map["category"]].astype(str).str.strip().str.lower(),
        }
    )
    norm_df["category"] = norm_df["category"].replace({"sport": "sports"})
    return norm_df


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def find_near_duplicate_indices(texts: List[str], threshold: float = 0.92) -> List[int]:
    """Identify indices of near-duplicate articles using TF-IDF cosine similarity.

    Keeps the first occurrence and marks subsequent articles with similarity >= threshold.
    """
    if len(texts) < 2:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    tfidf = vectorizer.fit_transform(texts)
    # Process in chunks to keep memory usage bounded
    n = tfidf.shape[0]
    drop_indices = set()
    chunk_size = 300
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_block = cosine_similarity(tfidf[start:end], tfidf)
        for local_i in range(end - start):
            global_i = start + local_i
            if global_i in drop_indices:
                continue
            row = sim_block[local_i]
            # Check only higher indices so the earliest copy is retained
            matches = np.where(row[global_i + 1 :] >= threshold)[0]
            for offset in matches:
                drop_indices.add(global_i + 1 + int(offset))
    return sorted(drop_indices)


def clean_and_validate_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Filter target categories, remove invalid/missing rows, and deduplicate."""
    stats: Dict[str, object] = {
        "raw_total_articles": int(len(raw_df)),
        "raw_category_counts": {str(k): int(v) for k, v in raw_df["category"].value_counts().to_dict().items()},
    }

    df = raw_df.copy()
    df["category"] = df["category"].astype(str).str.strip().str.lower().replace({"sport": "sports"})

    # Exclude 'tech' or any non-target category
    non_target_mask = ~df["category"].isin(TARGET_CATEGORIES)
    stats["excluded_other_categories"] = int(non_target_mask.sum())
    df = df[~non_target_mask].copy()

    # Handle missing values
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df.loc[df["title"].str.lower() == "nan", "title"] = ""
    df.loc[df["text"].str.lower() == "nan", "text"] = ""

    missing_title_count = int((df["title"] == "").sum())
    missing_text_count = int((df["text"] == "").sum())
    invalid_both_mask = (df["title"] == "") & (df["text"] == "")
    too_short_mask = (df["title"].str.len() + df["text"].str.len()) < 20
    invalid_count = int((invalid_both_mask | too_short_mask).sum())

    stats["missing_title_in_target"] = missing_title_count
    stats["missing_text_in_target"] = missing_text_count
    stats["removed_missing_or_invalid"] = invalid_count

    df = df[~(invalid_both_mask | too_short_mask)].copy().reset_index(drop=True)

    # Exact duplicate removal on normalized combined text
    combined = [combine_headline_and_text(t, b) for t, b in zip(df["title"], df["text"])]
    norm_combined = [_normalize_for_dedup(c) for c in combined]
    df["_norm_text"] = norm_combined
    exact_dup_mask = df.duplicated(subset=["_norm_text"], keep="first")
    stats["removed_exact_duplicates"] = int(exact_dup_mask.sum())
    df = df[~exact_dup_mask].copy().reset_index(drop=True)

    # Near-duplicate removal (TF-IDF cosine >= 0.92)
    near_dup_indices = find_near_duplicate_indices(df["_norm_text"].tolist(), threshold=0.92)
    stats["removed_near_duplicates"] = int(len(near_dup_indices))
    if near_dup_indices:
        df = df.drop(index=near_dup_indices).reset_index(drop=True)

    df = df.drop(columns=["_norm_text"])
    df["article_id"] = range(1, len(df) + 1)
    df = df[["article_id", "title", "text", "category"]]

    stats["cleaned_total_articles"] = int(len(df))
    stats["cleaned_category_counts"] = {str(k): int(v) for k, v in df["category"].value_counts().to_dict().items()}
    return df, stats


def create_sample_articles_csv(cleaned_df: pd.DataFrame) -> None:
    """Create a sample CSV template for Bulk Classification using curated news examples."""
    samples = [
        {
            "title": "Parliament debates revised national budget and tax reforms",
            "text": "Lawmakers held an intense parliamentary session on Tuesday to review proposed income tax brackets, public infrastructure allocations, and regional funding bills ahead of the upcoming legislative vote.",
        },
        {
            "title": "National cricket squad clinches series victory in thrilling final",
            "text": "The national cricket team chased down the target with two overs remaining after a disciplined bowling display and an unbeaten century from the captain in front of a packed stadium.",
        },
        {
            "title": "Technology and banking shares lift stock markets to quarterly high",
            "text": "Major equity indices climbed after listed corporations reported stronger quarterly profit margins, steady revenue growth, and upbeat consumer demand forecasts from central bank analysts.",
        },
        {
            "title": "Acclaimed director's new drama sweeps international film festival awards",
            "text": "The independent cinema production won best picture and best screenplay at the annual festival, drawing praise from critics for its cinematography, orchestral score, and lead performances.",
        },
        {
            "title": "Government increases corporate tax rates on large multinational firms",
            "text": "The finance minister unveiled legislation raising statutory tax rates on large corporations while promising new treasury incentives for domestic manufacturing investment.",
        },
        {
            "title": "Star striker launches global sports apparel and media venture",
            "text": "The championship footballer announced a multi-million dollar business partnership with retail investors to build a lifestyle brand and documentary studio.",
        },
    ]
    sample_df = pd.DataFrame(samples)
    sample_df.to_csv(SAMPLE_ARTICLES_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/import and prepare NewsClassify AI dataset.")
    parser.add_argument("--import-csv", type=str, default=None, help="Optional path to local CSV file.")
    parser.add_argument("--import-zip", type=str, default=None, help="Optional path to local bbc-fulltext.zip.")
    args = parser.parse_args()

    ensure_directories()
    zip_path = Path(args.import_zip) if args.import_zip else (RAW_DATA_DIR / "bbc-fulltext.zip")

    if args.import_csv:
        print(f"Importing dataset from CSV: {args.import_csv}")
        raw_df = import_custom_csv(Path(args.import_csv))
        source_name = f"Local CSV ({args.import_csv})"
        readme_text = "User-imported CSV dataset."
    else:
        if not zip_path.exists():
            print(f"Downloading BBC News dataset from {BBC_DATASET_URL} ...")
            try:
                download_bbc_zip(zip_path)
                print(f"Downloaded archive to {zip_path}")
            except Exception as exc:
                print(f"Download failed: {exc}", file=sys.stderr)
                print(
                    "Fallback instructions: Place a CSV with columns (article_id,title,text,category) "
                    "and run `python -m src.download_data --import-csv path/to/file.csv`.",
                    file=sys.stderr,
                )
                sys.exit(1)
        else:
            print(f"Using existing archive at {zip_path}")

        raw_df, readme_text = parse_bbc_zip(zip_path)
        source_name = "BBC News Full-Text Dataset (Greene & Cunningham, UCD / ICML 2006)"

    raw_df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved raw dataset ({len(raw_df)} articles) to {RAW_DATA_PATH}")

    if readme_text:
        (RAW_DATA_DIR / "BBC_README.TXT").write_text(readme_text, encoding="utf-8")

    cleaned_df, stats = clean_and_validate_dataset(raw_df)
    stats["dataset_source"] = source_name
    stats["dataset_url"] = BBC_DATASET_URL
    stats["target_categories"] = TARGET_CATEGORIES

    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
    save_json(DATASET_STATS_PATH, stats)
    create_sample_articles_csv(cleaned_df)

    print(f"Saved cleaned dataset ({len(cleaned_df)} articles) to {CLEANED_DATA_PATH}")
    print("Category distribution:", stats["cleaned_category_counts"])
    print(
        f"Removed: {stats['excluded_other_categories']} non-target ('tech'), "
        f"{stats['removed_missing_or_invalid']} invalid, "
        f"{stats['removed_exact_duplicates']} exact duplicates, "
        f"{stats['removed_near_duplicates']} near-duplicates."
    )


if __name__ == "__main__":
    main()
