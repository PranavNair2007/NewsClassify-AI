"""SQLite database persistence layer for NewsClassify AI.

Stores classification logs, editorial review actions, verified feedback for
controlled retraining, and model version history using parameterized SQL.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_uid TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT 'default',
                headline TEXT NOT NULL,
                article_text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                second_category TEXT,
                second_confidence REAL,
                probabilities_json TEXT NOT NULL,
                decision_status TEXT NOT NULL,
                review_reason TEXT,
                vocab_coverage REAL NOT NULL,
                recognized_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                model_version TEXT NOT NULL,
                final_category TEXT,
                secondary_category TEXT,
                review_status TEXT NOT NULL DEFAULT 'auto_accepted',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS editorial_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                editor_action TEXT NOT NULL,
                approved_category TEXT NOT NULL,
                secondary_category TEXT,
                remarks TEXT,
                reviewed_by TEXT NOT NULL DEFAULT 'Newsroom Editor',
                reviewed_at TEXT NOT NULL,
                FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                headline TEXT NOT NULL,
                article_text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                verified_category TEXT NOT NULL,
                secondary_category TEXT,
                is_verified INTEGER NOT NULL DEFAULT 1,
                used_in_retraining INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT NOT NULL UNIQUE,
                accuracy REAL NOT NULL,
                macro_f1 REAL NOT NULL,
                alpha REAL NOT NULL,
                confidence_threshold REAL NOT NULL,
                training_samples INTEGER NOT NULL,
                feedback_samples_used INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 0,
                notes TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_prediction(
    result: Dict[str, Any],
    headline: str,
    article_text: str,
    session_id: str = "default",
    db_path: Path = DB_PATH,
) -> int:
    """Persist a single article classification result and return its row ID."""
    init_db(db_path)
    needs_review = bool(result.get("needs_review", False))
    review_status = "pending_review" if needs_review else "auto_accepted"
    final_category = None if needs_review else result["predicted_category"]
    article_uid = result.get("article_uid") or f"ART-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')[:18]}"

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                article_uid, session_id, headline, article_text,
                predicted_category, confidence, second_category, second_confidence,
                probabilities_json, decision_status, review_reason,
                vocab_coverage, recognized_tokens, total_tokens,
                latency_ms, model_version, final_category, review_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                article_uid,
                session_id,
                headline.strip() or "(No Headline)",
                article_text.strip(),
                result["predicted_category"],
                float(result["confidence"]),
                result.get("second_category"),
                float(result.get("second_confidence", 0.0)),
                json.dumps(result["probabilities"]),
                result["decision_status"],
                result.get("review_reason", ""),
                float(result.get("vocab_coverage", 0.0)),
                int(result.get("recognized_tokens", 0)),
                int(result.get("total_tokens", 0)),
                float(result.get("latency_ms", 0.0)),
                str(result.get("model_version", "v1.0.0")),
                final_category,
                review_status,
                _utc_now_iso(),
            ),
        )
        return int(cur.lastrowid)


def get_predictions(
    session_id: Optional[str] = None,
    review_status: Optional[str] = None,
    category: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 500,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Query prediction records with optional parameterized filters."""
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if session_id:
        clauses.append("session_id = ?")
        params.append(session_id)
    if review_status and review_status != "all":
        if review_status == "pending":
            clauses.append("review_status = ?")
            params.append("pending_review")
        elif review_status == "completed":
            clauses.append("review_status IN (?, ?)")
            params.extend(["approved", "corrected"])
        else:
            clauses.append("review_status = ?")
            params.append(review_status)
    if category and category != "all":
        clauses.append("(predicted_category = ? OR final_category = ?)")
        params.extend([category, category])
    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append("(headline LIKE ? OR article_text LIKE ? OR article_uid LIKE ?)")
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def submit_editorial_review(
    prediction_id: int,
    approved_category: str,
    editor_action: str,
    secondary_category: Optional[str] = None,
    remarks: str = "",
    reviewed_by: str = "Newsroom Editor",
    db_path: Path = DB_PATH,
) -> None:
    """Record an editorial decision and store verified feedback when appropriate."""
    init_db(db_path)
    action = editor_action.strip().lower()
    if action not in {"approved", "corrected"}:
        raise ValueError("editor_action must be 'approved' or 'corrected'")

    now = _utc_now_iso()
    sec_cat = secondary_category.strip().lower() if secondary_category and secondary_category != "none" else None

    with get_connection(db_path) as conn:
        pred_row = conn.execute(
            "SELECT headline, article_text, predicted_category FROM predictions WHERE id = ?",
            (int(prediction_id),),
        ).fetchone()
        if pred_row is None:
            raise ValueError(f"Prediction ID {prediction_id} not found.")

        conn.execute(
            """
            UPDATE predictions
            SET final_category = ?, secondary_category = ?, review_status = ?
            WHERE id = ?
            """,
            (approved_category.strip().lower(), sec_cat, action, int(prediction_id)),
        )

        conn.execute(
            """
            INSERT INTO editorial_reviews (
                prediction_id, editor_action, approved_category,
                secondary_category, remarks, reviewed_by, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(prediction_id),
                action,
                approved_category.strip().lower(),
                sec_cat,
                remarks.strip(),
                reviewed_by.strip() or "Newsroom Editor",
                now,
            ),
        )

        # Store verified feedback for controlled future retraining
        conn.execute(
            """
            INSERT INTO feedback (
                prediction_id, headline, article_text, predicted_category,
                verified_category, secondary_category, is_verified, used_in_retraining, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?)
            """,
            (
                int(prediction_id),
                pred_row["headline"],
                pred_row["article_text"],
                pred_row["predicted_category"],
                approved_category.strip().lower(),
                sec_cat,
                now,
            ),
        )


def get_verified_feedback(unused_only: bool = False, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return verified editorial feedback entries."""
    init_db(db_path)
    sql = "SELECT * FROM feedback WHERE is_verified = 1"
    if unused_only:
        sql += " AND used_in_retraining = 0"
    sql += " ORDER BY id ASC"
    with get_connection(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    return [dict(r) for r in rows]


def mark_feedback_used(feedback_ids: List[int], db_path: Path = DB_PATH) -> None:
    """Mark verified feedback rows as incorporated into a retrained model."""
    if not feedback_ids:
        return
    init_db(db_path)
    placeholders = ",".join("?" for _ in feedback_ids)
    with get_connection(db_path) as conn:
        conn.execute(
            f"UPDATE feedback SET used_in_retraining = 1 WHERE id IN ({placeholders})",
            [int(fid) for fid in feedback_ids],
        )


def register_model_version(
    version: str,
    accuracy: float,
    macro_f1: float,
    alpha: float,
    confidence_threshold: float,
    training_samples: int,
    feedback_samples_used: int = 0,
    is_active: bool = True,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> None:
    """Insert or update a model version record in SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if is_active:
            conn.execute("UPDATE model_versions SET is_active = 0")
        conn.execute(
            """
            INSERT OR REPLACE INTO model_versions (
                version, accuracy, macro_f1, alpha, confidence_threshold,
                training_samples, feedback_samples_used, is_active, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version,
                float(accuracy),
                float(macro_f1),
                float(alpha),
                float(confidence_threshold),
                int(training_samples),
                int(feedback_samples_used),
                1 if is_active else 0,
                notes,
                _utc_now_iso(),
            ),
        )


def get_dashboard_counts(session_id: Optional[str] = None, db_path: Path = DB_PATH) -> Dict[str, int]:
    """Return summary counts for Home Dashboard metrics."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if session_id:
            total = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE session_id = ? AND review_status = 'pending_review'",
                (session_id,),
            ).fetchone()[0]
            reviewed = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE session_id = ? AND review_status IN ('approved', 'corrected')",
                (session_id,),
            ).fetchone()[0]
        else:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE review_status = 'pending_review'"
            ).fetchone()[0]
            reviewed = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE review_status IN ('approved', 'corrected')"
            ).fetchone()[0]
    return {
        "total_classified": int(total),
        "pending_review": int(pending),
        "reviewed_count": int(reviewed),
    }


def get_model_versions(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return all registered model versions newest first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]
