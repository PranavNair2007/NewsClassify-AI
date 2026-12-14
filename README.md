# NewsClassify AI — Intelligent News Article Categoriser

**Case Study No. 28: Multi-Class Naive Bayes for a Digital Newspaper**

NewsClassify AI is an end-to-end Machine Learning newsroom application that automatically categorises incoming news headlines and articles into **Politics**, **Sports**, **Business**, and **Entertainment** using **Bag of Words (`CountVectorizer`)** and **Multinomial Naive Bayes (`MultinomialNB`)**, while forwarding low-confidence, overlapping, or low-vocabulary stories to an **Editorial Review Queue**.

---

## Key Features & Capabilities

- **9-Page Newsroom Streamlit Dashboard (`app.py` + `pages/`):**
  1. **Home Dashboard:** Real-time dataset KPIs, model performance, database activity, and quick navigation.
  2. **Classify News:** Single-article classification with category probabilities, interactive Plotly chart, vocabulary coverage, latency, and token log-likelihood lift evidence.
  3. **Bulk Classification:** Upload CSV batches with column mapping, progress tracking, review flagging, and downloadable results CSV + sample template.
  4. **Dataset & EDA:** Corpus cleaning audit, category balance analysis, article length histograms, top words per category, and word clouds.
  5. **Model Performance:** Held-out test metrics, confusion matrix heatmap, model comparison (NB vs. Logistic Regression, Linear SVM, Decision Tree, Random Forest), threshold trade-off, and misclassified article diagnostics.
  6. **Naive Bayes Explained:** Bayes' theorem, Laplace smoothing, zero-frequency vs. OOV analysis, mandatory worked `"Cricket team wins"` walkthrough, and an interactive live calculator.
  7. **Editorial Review:** Human-in-the-loop approval/correction queue with optional secondary category tagging and SQLite verified feedback storage.
  8. **Prediction History:** Searchable, filterable classification audit log with session isolation toggle and CSV export.
  9. **About Project:** Case study overview, architecture, limitations, attribution, and editable student details.
- **Controlled Retraining (`src/retrain_model.py`):** Merges verified editor feedback with the training split, evaluates a candidate pipeline against the protected test set, and promotes only upon explicit `--approve` confirmation without regression.

---

## Verified Model Results (BBC News 4-Section Corpus)

- **Dataset:** BBC News Full-Text Dataset (D. Greene & P. Cunningham, UCD / ICML 2006)
  - Raw corpus: `2,225` articles (`5` categories) → excluded `401` `tech` → removed `48` exact + `37` near-duplicates → **`1,739` cleaned articles**
  - Section distribution: Business `497` (`28.58%`), Sports `489` (`28.12%`), Politics `391` (`22.48%`), Entertainment `362` (`20.82%`)
  - Stratified split (`random_state=42`): `1,217` train (70%) / `261` validation (15%) / `261` test (15%)
- **Selected Pipeline Configuration:**
  - `TextPreprocessor` (news-aware stop-word filtering preserving `"bill"`, `"interest"`, `"show"`, `"us"`)
  - `CountVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.90, max_features=15000)`
  - `MultinomialNB(alpha=0.1)` (tuned on validation data; improved over baseline `alpha=1.0`)
- **Held-Out Test Set Performance (`261` articles):**
  - **Accuracy:** `98.08%`
  - **Macro Precision:** `98.10%` | **Macro Recall:** `98.10%` | **Macro F1:** `98.09%`
  - **Mean Single-Article Latency:** `0.621 ms`
  - **Misclassified Test Articles:** `5 / 261` (all cross-section stories)

---

## Local Installation & Execution

### 1. Create and Activate Virtual Environment

```bash
python3 -m venv .venv
```

- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (Command Prompt / PowerShell):**
  ```cmd
  .venv\Scripts\activate
  ```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Download or Import Dataset

```bash
python -m src.download_data
```

*Offline fallback (import your own CSV with `article_id,title,text,category` columns):*

```bash
python -m src.download_data --import-csv path/to/articles.csv
```

### 4. Run EDA, Training & Evaluation

```bash
python -m src.eda
python -m src.train_model
python -m src.evaluate_model
```

### 5. Run Automated Tests

```bash
python -m pytest -v
```

### 6. Start the Streamlit Application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 7. Controlled Retraining (Optional, After Editor Reviews)

```bash
python -m src.retrain_model            # Dry-run evaluation against protected test set
python -m src.retrain_model --approve  # Promote new model version if Macro F1 does not regress
```

---

## Streamlit Community Cloud Deployment

1. Push this repository to **GitHub** (the pre-trained model `models/news_classifier.joblib`, `models/model_metadata.json`, `results/`, `assets/charts/`, and `data/processed/eda_summary.json` are self-contained inside the repository; copyrighted BBC raw CSVs are excluded via `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path: **`app.py`**.
4. Click **Deploy**. Streamlit installs `requirements.txt` and applies `.streamlit/config.toml` automatically.

### Deployment Notes & Troubleshooting
- **Ephemeral SQLite Storage:** Streamlit Community Cloud resets local container files (including `database/newsroom.db`) across restarts/redeploys. For persistent multi-editor production use, connect a managed PostgreSQL database (e.g., Supabase or Neon).
- **Confidential Newsroom Data:** Do not paste embargoed or confidential drafts into a shared public cloud demo instance.
- **Missing Model Error:** If `models/news_classifier.joblib` is missing locally, run `python -m src.download_data && python -m src.train_model && python -m src.evaluate_model`.

---

## Technical Documentation & Diagrams

- `documentation/diagrams/` (7 Mermaid `.mmd` sources + rendered `.png` architecture & workflow diagrams)
- `documentation/dataset_description.md`
- `documentation/mathematical_calculations.md`
- `documentation/risk_analysis.md`
- `documentation/viva_questions.md`

---

## Dataset Licence & Attribution

Original BBC News articles are copyright © BBC, collected by D. Greene & P. Cunningham (University College Dublin, ICML 2006) for non-commercial academic research (`http://mlg.ucd.ie/datasets/bbc.html`).
