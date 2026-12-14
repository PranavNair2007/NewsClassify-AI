# Dataset Description — NewsClassify AI

## 1. Primary Dataset Source & Attribution

- **Dataset Name:** BBC News Full-Text Dataset
- **Authors:** Derek Greene and Pádraig Cunningham (Insight Centre for Data Analytics, University College Dublin)
- **Publication Reference:** D. Greene and P. Cunningham, *"Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering"*, Proc. ICML 2006.
- **Official URL:** http://mlg.ucd.ie/datasets/bbc.html
- **Archive URL:** http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip
- **Time Period:** 2004–2005 BBC News website stories
- **Licence / Terms of Use:** All rights, including copyright, in the content of the original articles are owned by the BBC. The dataset is provided for non-commercial academic research use. Per redistribution terms, NewsClassify AI stores the acquisition/cleaning pipeline (`src/download_data.py`) and precomputed EDA/model artifacts while instructing users to download the archive directly from the official UCD source.

## 2. Raw vs. Cleaned Corpus Audit

| Stage | Article Count | Notes |
|---|---:|---|
| Raw BBC Corpus (5 natural sections) | 2,225 | `business`, `entertainment`, `politics`, `sport`, `tech` |
| Excluded Category (`tech`) | -401 | Excluded per Case Study No. 28 (4-section scope) |
| Missing / Invalid Rows Removed | 0 | All remaining articles had valid headlines, body text, and labels |
| Exact Duplicates Removed | -48 | Identified via normalized combined `title + text` string matching |
| Near-Duplicates Removed | -37 | Identified via TF-IDF cosine similarity >= 0.92 |
| **Final Cleaned Dataset (4 sections)** | **1,739** | Saved to `data/processed/bbc_cleaned.csv` |

## 3. Category Distribution & Class Balance

| Category | Article Count | Share (%) | Avg. Raw Words | Avg. Clean Words | Category Vocabulary |
|---|---:|---:|---:|---:|---:|
| Business | 497 | 28.58% | 328.00 | 183.19 | 10,756 |
| Sports | 489 | 28.12% | — | — | — |
| Politics | 391 | 22.48% | — | — | — |
| Entertainment | 362 | 20.82% | — | — | — |
| **Total** | **1,739** | **100.00%** | **357.09** | **192.33** | **24,166** |

- **Max-to-Min Imbalance Ratio:** `1.37 : 1` (`497 / 362`)
- **Balance Conclusion:** Because all four categories contain between 362 and 497 articles (ratio < 1.5), the corpus is reasonably balanced. Synthetic oversampling techniques such as **SMOTE** are **not** applied because interpolating sparse integer word-count vectors produces fractional non-integer pseudo-counts that violate Multinomial Naive Bayes generative assumptions and can distort word-frequency priors. Instead, we use **stratified 70/15/15 splitting** (`1,217` train / `261` validation / `261` test) and report **Macro F1-score** alongside overall accuracy.

## 4. Standard CSV Schema

```csv
article_id,title,text,category
1,Government announces new policy,The government announced a new economic policy...,politics
2,India wins cricket match,The national cricket team secured a victory...,sports
3,Stock markets rise,Investors responded positively to company earnings...,business
4,New movie breaks records,The film achieved strong box office collections...,entertainment
```

*(Rows above are illustrative schema examples.)*

## 5. Manual Import Fallback Instructions

If network download from UCD is unavailable in an offline environment, place a labelled CSV matching the schema above and run:

```bash
python -m src.download_data --import-csv path/to/your_articles.csv
```
