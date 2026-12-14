"""Generate editable Mermaid (.mmd) sources and high-resolution PNG diagrams."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DIAGRAMS_DIR = Path(__file__).resolve().parent.parent / "documentation" / "diagrams"

MERMAID_SOURCES = {
    "system_architecture.mmd": """flowchart LR
    U[User / Journalist] --> UI[Streamlit Newsroom Interface]
    UI --> PP[Text Preprocessing Pipeline]
    PP --> CV[CountVectorizer Bag of Words]
    CV --> MNB[Multinomial Naive Bayes]
    MNB --> PR[Category Probability Scores]
    PR --> CD{Confidence & Vocab Decision}
    CD -->|High Confidence >= 80% & Margin >= 15 pp| AC[Automatic Classification]
    CD -->|Low Confidence / Overlap / Low Vocab| ER[Editorial Review Queue]
    AC --> DB[(SQLite Newsroom Database)]
    ER --> ED[Human Editor Decision]
    ED --> DB
""",
    "model_training_flowchart.mmd": """flowchart TD
    A[BBC News Dataset Collection] --> B[Data Cleaning & Deduplication]
    B --> C[Exploratory Data Analysis]
    C --> D[Stratified Split 70/15/15]
    D --> E[CountVectorizer Fit on Train Only]
    E --> F[Multinomial Naive Bayes Training]
    F --> G[Validation Tuning: Alpha & Thresholds]
    G --> H[Held-Out Test Set Evaluation]
    H --> I[Save Joblib Pipeline & Metadata]
    I --> J[Streamlit Cloud Deployment]
""",
    "editorial_decision_flowchart.mmd": """flowchart TD
    A[Article Input: Headline + Body] --> B[Preprocess & Predict Probabilities]
    B --> C{Recognized Tokens >= 2 & Vocab Coverage >= 20%?}
    C -->|No| F[Flag: Uncertain / Out-of-Domain Review]
    C -->|Yes| D{Top1 - Top2 >= 15 pp?}
    D -->|No| E[Flag: Overlapping Categories Review]
    D -->|Yes| G{Max Probability >= 80%?}
    G -->|Yes| H[Auto-Categorise Primary Section]
    G -->|No| I[Forward to Editorial Review Queue]
    F --> J[Human Editor Approval or Correction]
    E --> J
    I --> J
    J --> K[Store Verified Feedback in SQLite]
""",
    "continuous_learning_flowchart.mmd": """flowchart LR
    A[Editor Feedback] --> B[Verification & Deduplication]
    B --> C[Merge with Original Train Split]
    C --> D[Retrain Candidate Pipeline]
    D --> E[Evaluate on Protected Test Set]
    E --> F{Macro F1 >= Current Model & Approved?}
    F -->|Yes| G[Promote New Version & Mark Feedback Used]
    F -->|No| H[Reject Candidate / Keep Active Model]
""",
    "use_case_diagram.mmd": """flowchart LR
    Reporter((Reporter / User)) --> UC1([Classify Single Article])
    Reporter --> UC2([Upload Bulk CSV Batch])
    Reporter --> UC3([Explore Dataset & EDA])
    Reporter --> UC4([Learn Naive Bayes Math])
    Editor((Newsroom Editor)) --> UC5([Review Flagged Articles])
    Editor --> UC6([Approve or Correct Category])
    Editor --> UC7([Assign Secondary Category])
    Editor --> UC8([Audit & Export History])
    MLEng((ML Engineer)) --> UC9([Run Evaluation Metrics])
    MLEng --> UC10([Controlled Retraining])
""",
    "data_flow_diagram.mmd": """flowchart TD
    ExtUser([Newsroom User / Editor]) -->|Headline, Body or CSV| P1((1.0 Text Preprocessing))
    P1 -->|Normalized Tokens| P2((2.0 Feature Extraction & Inference))
    D1[(Saved Joblib Pipeline)] -->|Vocabulary & Log-Probs| P2
    P2 -->|Probabilities & Vocab Coverage| P3((3.0 Confidence Triage))
    P3 -->|Logged Prediction| D2[(SQLite predictions Table)]
    P3 -->|Flagged Item| P4((4.0 Editorial Review))
    ExtUser -->|Approve / Correct| P4
    P4 -->|Verified Label| D3[(SQLite feedback Table)]
    D3 -->|Verified Batch| P5((5.0 Controlled Retrain))
    P5 -->|Approved Version| D1
""",
    "database_er_diagram.mmd": """erDiagram
    PREDICTIONS ||--o{ EDITORIAL_REVIEWS : "reviewed_by"
    PREDICTIONS ||--o{ FEEDBACK : "generates"
    PREDICTIONS {
        int id PK
        string article_uid
        string session_id
        string headline
        string article_text
        string predicted_category
        float confidence
        string second_category
        string decision_status
        string final_category
        string secondary_category
        string review_status
        string model_version
        string created_at
    }
    EDITORIAL_REVIEWS {
        int id PK
        int prediction_id FK
        string editor_action
        string approved_category
        string secondary_category
        string remarks
        string reviewed_by
        string reviewed_at
    }
    FEEDBACK {
        int id PK
        int prediction_id FK
        string headline
        string article_text
        string predicted_category
        string verified_category
        int is_verified
        int used_in_retraining
        string created_at
    }
    MODEL_VERSIONS {
        int id PK
        string version
        float accuracy
        float macro_f1
        float alpha
        float confidence_threshold
        int training_samples
        int feedback_samples_used
        int is_active
        string created_at
    }
""",
}


def _draw_box(ax, x, y, w, h, text, fc="#1E293B", ec="#0F172A", tc="white", fontsize=9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fontsize, fontweight="bold")


def _draw_arrow(ax, x1, y1, x2, y2, label=""):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color="#334155", linewidth=1.4)
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")


def _render_horizontal_pipeline(title: str, nodes: List[Tuple[str, str]], out_path: Path):
    fig, ax = plt.subplots(figsize=(13, 3.6), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    n = len(nodes)
    margin = 0.03
    gap = 0.025
    w = (1 - 2 * margin - (n - 1) * gap) / n
    h = 0.34
    y = 0.32
    for i, (label, color) in enumerate(nodes):
        x = margin + i * (w + gap)
        _draw_box(ax, x, y, w, h, label, fc=color, ec="#0F172A", fontsize=8.3)
        if i < n - 1:
            _draw_arrow(ax, x + w, y + h / 2, x + w + gap, y + h / 2)

    ax.text(0.5, 0.88, title, ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_diagrams() -> List[Path]:
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    for fname, content in MERMAID_SOURCES.items():
        mmd_path = DIAGRAMS_DIR / fname
        mmd_path.write_text(content, encoding="utf-8")
        generated.append(mmd_path)

    # 1. System Architecture
    _render_horizontal_pipeline(
        "NewsClassify AI — End-to-End System Architecture",
        [
            ("User /\nNewsroom", "#0F172A"),
            ("Streamlit\nWeb UI", "#1E293B"),
            ("Text\nPreprocessing", "#1E293B"),
            ("CountVectorizer\n(Bag of Words)", "#3B82F6"),
            ("Multinomial\nNaive Bayes", "#3B82F6"),
            ("Confidence &\nVocab Triage", "#D97706"),
            ("Auto-Classify\nor Editor Review", "#16A34A"),
            ("SQLite\nFeedback DB", "#0F172A"),
        ],
        DIAGRAMS_DIR / "system_architecture.png",
    )

    # 2. Model Training Flowchart
    _render_horizontal_pipeline(
        "Model Training, Validation & Deployment Pipeline",
        [
            ("BBC Dataset\n(2,225 raw)", "#0F172A"),
            ("Clean & Dedup\n(1,739 kept)", "#1E293B"),
            ("EDA &\nDiagnostics", "#1E293B"),
            ("Stratified Split\n70 / 15 / 15", "#3B82F6"),
            ("Fit Vectorizer\n(Train Only)", "#3B82F6"),
            ("Train & Tune\nMultinomialNB", "#3B82F6"),
            ("Test Evaluation\n(98.08% Acc.)", "#16A34A"),
            ("Save Joblib &\nDeploy App", "#0F172A"),
        ],
        DIAGRAMS_DIR / "model_training_flowchart.png",
    )

    # 3. Editorial Decision Flowchart
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(0.5, 0.94, "Editorial Confidence & Overlap Decision Flowchart", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    _draw_box(ax, 0.04, 0.65, 0.18, 0.17, "Article Input\n(Headline + Body)", fc="#0F172A")
    _draw_box(ax, 0.27, 0.65, 0.20, 0.17, "Predict Probs &\nVocab Coverage", fc="#3B82F6")
    _draw_box(ax, 0.53, 0.65, 0.20, 0.17, "Tokens >= 2 &\nCoverage >= 20%?", fc="#1E293B")
    _draw_box(ax, 0.78, 0.65, 0.18, 0.17, "Max Prob >= 80%\n& Margin >= 15pp?", fc="#1E293B")

    _draw_box(ax, 0.78, 0.20, 0.18, 0.18, "Auto-Categorise\nPrimary Section", fc="#16A34A")
    _draw_box(ax, 0.42, 0.20, 0.26, 0.18, "Editorial Review Queue\n(Low Conf / Overlap / OOV)", fc="#D97706")
    _draw_box(ax, 0.06, 0.20, 0.26, 0.18, "Editor Approves / Corrects\n-> Verified Feedback DB", fc="#0F172A")

    _draw_arrow(ax, 0.22, 0.735, 0.27, 0.735)
    _draw_arrow(ax, 0.47, 0.735, 0.53, 0.735)
    _draw_arrow(ax, 0.73, 0.735, 0.78, 0.735, "Yes")
    _draw_arrow(ax, 0.63, 0.65, 0.55, 0.38, "No")
    _draw_arrow(ax, 0.87, 0.65, 0.87, 0.38, "Yes")
    _draw_arrow(ax, 0.78, 0.69, 0.64, 0.38, "No")
    _draw_arrow(ax, 0.42, 0.29, 0.32, 0.29)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "editorial_decision_flowchart.png")
    plt.close(fig)

    # 4. Continuous Learning Flowchart
    _render_horizontal_pipeline(
        "Controlled Continuous Learning Pipeline (Human-Verified)",
        [
            ("Editorial\nCorrection", "#D97706"),
            ("Verify &\nDeduplicate", "#1E293B"),
            ("Merge with\nTrain Corpus", "#3B82F6"),
            ("Train Candidate\nPipeline", "#3B82F6"),
            ("Protected Test\nEvaluation", "#1E293B"),
            ("Manual Approval\nGate", "#16A34A"),
            ("Promote Model\nVersion", "#0F172A"),
        ],
        DIAGRAMS_DIR / "continuous_learning_flowchart.png",
    )

    # 5. Use Case Diagram
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(0.5, 0.94, "NewsClassify AI — System Use Case Diagram", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    _draw_box(ax, 0.05, 0.65, 0.18, 0.16, "Reporter /\nUser", fc="#0F172A")
    _draw_box(ax, 0.05, 0.36, 0.18, 0.16, "Newsroom\nEditor", fc="#D97706")
    _draw_box(ax, 0.05, 0.08, 0.18, 0.16, "ML Engineer", fc="#3B82F6")

    use_cases = [
        (0.36, 0.76, "Classify Single Article"),
        (0.68, 0.76, "Bulk CSV Classification"),
        (0.36, 0.58, "Explore Dataset & Math"),
        (0.68, 0.58, "Inspect Model Metrics"),
        (0.36, 0.36, "Review Flagged Articles"),
        (0.68, 0.36, "Approve / Correct & Secondary Tag"),
        (0.36, 0.14, "Export Prediction History"),
        (0.68, 0.14, "Run Controlled Retraining"),
    ]
    for x, y, lbl in use_cases:
        _draw_box(ax, x, y, 0.27, 0.12, lbl, fc="#F8FAFC", ec="#3B82F6", tc="#0F172A", fontsize=8.5)

    _draw_arrow(ax, 0.23, 0.75, 0.36, 0.82)
    _draw_arrow(ax, 0.23, 0.73, 0.68, 0.80)
    _draw_arrow(ax, 0.23, 0.70, 0.36, 0.64)
    _draw_arrow(ax, 0.23, 0.44, 0.36, 0.42)
    _draw_arrow(ax, 0.23, 0.42, 0.68, 0.42)
    _draw_arrow(ax, 0.23, 0.40, 0.36, 0.20)
    _draw_arrow(ax, 0.23, 0.16, 0.68, 0.62)
    _draw_arrow(ax, 0.23, 0.14, 0.68, 0.20)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "use_case_diagram.png")
    plt.close(fig)

    # 6. Data Flow Diagram
    _render_horizontal_pipeline(
        "Level-1 Data Flow Diagram (DFD)",
        [
            ("External User\n(Headline/CSV)", "#0F172A"),
            ("1.0 Text\nPreprocessing", "#1E293B"),
            ("2.0 BoW +\nNaive Bayes", "#3B82F6"),
            ("3.0 Confidence\nTriage", "#D97706"),
            ("4.0 Editorial\nReview Desk", "#16A34A"),
            ("5.0 SQLite\nPredictions/FB", "#0F172A"),
        ],
        DIAGRAMS_DIR / "data_flow_diagram.png",
    )

    # 7. Database ER Diagram
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(0.5, 0.94, "SQLite Newsroom Database — Entity-Relationship Diagram", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    _draw_box(ax, 0.04, 0.20, 0.25, 0.64,
              "predictions\n-----------------\nPK id\narticle_uid\nsession_id\nheadline, article_text\npredicted_category\nconfidence, second_category\ndecision_status\nfinal_category\nreview_status, created_at",
              fc="#0F172A", fontsize=8.0)
    _draw_box(ax, 0.38, 0.54, 0.26, 0.30,
              "editorial_reviews\n-----------------\nPK id\nFK prediction_id\neditor_action\napproved_category\nsecondary_category\nremarks, reviewed_by",
              fc="#1E293B", fontsize=8.0)
    _draw_box(ax, 0.38, 0.14, 0.26, 0.32,
              "feedback\n-----------------\nPK id\nFK prediction_id\nheadline, article_text\nverified_category\nis_verified\nused_in_retraining",
              fc="#3B82F6", fontsize=8.0)
    _draw_box(ax, 0.72, 0.32, 0.24, 0.38,
              "model_versions\n-----------------\nPK id\nversion\naccuracy, macro_f1\nalpha\nconfidence_threshold\ntraining_samples\nis_active, created_at",
              fc="#16A34A", fontsize=8.0)

    _draw_arrow(ax, 0.29, 0.65, 0.38, 0.69, "1 : N")
    _draw_arrow(ax, 0.29, 0.34, 0.38, 0.30, "1 : N")
    _draw_arrow(ax, 0.64, 0.30, 0.72, 0.48, "Retrain")

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "database_er_diagram.png")
    plt.close(fig)

    for png in DIAGRAMS_DIR.glob("*.png"):
        generated.append(png)
    return generated


if __name__ == "__main__":
    files = generate_all_diagrams()
    print(f"Generated {len(files)} diagram files in {DIAGRAMS_DIR}")
