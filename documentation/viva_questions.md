# Viva Preparation — 32 Questions & Concise Answers

1. **What is Machine Learning?**
   Machine Learning is a branch of artificial intelligence where algorithms learn patterns from historical data to make predictions or decisions on unseen data without being explicitly programmed with fixed rules.

2. **Why is NewsClassify AI a supervised learning problem?**
   Because the model is trained on labelled news articles where each article already has a known target category (`Politics`, `Sports`, `Business`, or `Entertainment`).

3. **What is text classification?**
   Text classification is the task of automatically assigning predefined categories or labels to unstructured text documents such as news articles, emails, or reviews.

4. **What is multi-class classification, and how does it differ from multi-label classification?**
   Multi-class classification assigns **one** mutually exclusive category out of three or more classes (here 4 news sections). Multi-label classification allows a single document to belong to multiple classes simultaneously. NewsClassify AI is a single-label multi-class classifier that flags overlapping stories for human secondary tagging.

5. **What is Bayes' Theorem?**
   Bayes' Theorem calculates the updated (posterior) probability of a hypothesis $C$ given observed evidence $D$: $P(C \mid D) = \frac{P(D \mid C) \times P(C)}{P(D)}$.

6. **What is Naive Bayes, and why is it called "Naive"?**
   Naive Bayes is a probabilistic classifier based on Bayes' Theorem. It is called "naive" because it assumes all words (features) in a document occur independently of each other given the class label—an assumption rarely strictly true in natural language, yet highly effective in practice.

7. **Why use Multinomial Naive Bayes specifically for news articles?**
   Multinomial Naive Bayes is designed for discrete integer feature counts (word frequencies), works efficiently on high-dimensional sparse text matrices, trains in milliseconds (`3.41 ms` here), supports multiple classes natively, and is easy to interpret mathematically.

8. **What is a prior probability $P(C)$?**
   The baseline probability of a category before reading the article, computed as the fraction of training articles belonging to category $C$.

9. **What is likelihood $P(D \mid C)$?**
   The probability of observing the document's words assuming the article belongs to category $C$, computed as the product of individual word likelihoods $P(w_i \mid C)$.

10. **What is posterior probability $P(C \mid D)$?**
    The final normalized probability that document $D$ belongs to category $C$ after combining prior belief $P(C)$ and word likelihood $P(D \mid C)$.

11. **What is the zero-frequency problem?**
    If a word in a test article never appeared in training articles of category $C$, its unsmoothed likelihood $P(w \mid C)$ is $0$. Multiplying probabilities together makes the entire category score $0$, ignoring all other strong evidence in the article.

12. **How does Laplace smoothing solve the zero-frequency problem?**
    Laplace (additive) smoothing adds a positive constant $\alpha$ to every word count in the numerator and $\alpha \times |V|$ to the denominator: $P(w \mid C) = \frac{\text{Count}(w, C) + \alpha}{\text{Total words in } C + \alpha |V|}$, ensuring non-zero probabilities for every vocabulary word.

13. **Why did we select $\alpha = 0.1$ instead of $\alpha = 1.0$?**
    Using $\alpha = 1.0$ as the baseline gave `97.32%` validation accuracy (`0.9720` Macro F1), whereas tuning $\alpha$ on validation data showed $\alpha = 0.1$ achieved `98.47%` accuracy (`0.9846` Macro F1) because mild smoothing avoids diluting rare but strongly topical keywords.

14. **Why does MultinomialNB compute probabilities in log space?**
    Multiplying hundreds of small word probabilities causes floating-point underflow toward zero. Taking logarithms converts products into sums ($\log P(C) + \sum f_i \log P(w_i \mid C)$), preserving numerical stability.

15. **What is tokenization?**
    Tokenization splits raw text into individual word units (tokens) after cleaning punctuation, URLs, HTML tags, and normalizing case.

16. **What are stop words, and why did we preserve certain words like `"bill"`, `"interest"`, and `"show"`?**
    Stop words are frequent grammar filler words like `"the"`, `"is"`, and `"of"`. Standard stop-word lists (like sklearn's Glasgow list) mistakenly include `"bill"`, `"interest"`, and `"show"`, which carry strong topical meaning in Politics, Business, and Entertainment news, so we preserved them.

17. **What is the Bag of Words (BoW) representation?**
    Bag of Words represents each document as a vector of integer counts measuring how many times each vocabulary word appears in the document, ignoring word grammar order.

18. **What does `CountVectorizer` do?**
    Scikit-learn's `CountVectorizer` builds a vocabulary dictionary from the training corpus and converts documents into a sparse matrix of token counts (we used unigrams and bigrams with `min_df=2`, `max_df=0.90`, `max_features=15000`).

19. **How does Bag of Words differ from TF-IDF, and why did we use Bag of Words?**
    BoW uses raw integer word counts, whereas TF-IDF weights words by inverse document frequency into continuous decimals. Multinomial Naive Bayes models discrete count distributions, and in our validation experiment BoW outperformed TF-IDF (`97.32%` vs. `96.55%` at $\alpha=1.0$).

20. **What happens when a completely unknown word (out-of-vocabulary) appears during prediction?**
    `CountVectorizer` ignores words absent from the training vocabulary rather than crashing. To stay safe on unfamiliar articles, NewsClassify AI checks recognized vocabulary coverage and flags low-coverage inputs for editorial review.

21. **Why do we split data into Training (70%), Validation (15%), and Testing (15%) sets?**
    Training fits model parameters; validation tunes hyperparameters ($\alpha$, n-grams, thresholds) without touching test data; testing provides an unbiased final evaluation on unseen articles.

22. **What is data leakage, and how did we prevent it?**
    Data leakage happens when information from validation/test sets influences training, inflating accuracy. We prevented it by removing exact (`48`) and near-duplicate (`37`) articles before splitting and fitting `CountVectorizer` strictly on the training split inside a Scikit-learn `Pipeline`.

23. **What is a confusion matrix?**
    A table comparing actual true labels (rows) against predicted labels (columns), showing correct predictions on the diagonal and specific category confusions off the diagonal.

24. **Define Precision, Recall, and F1-score.**
    - **Precision** $= \frac{TP}{TP + FP}$: accuracy of positive predictions for a category.
    - **Recall** $= \frac{TP}{TP + FN}$: proportion of true articles in a category correctly found.
    - **F1-score** $= \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$: harmonic mean balancing Precision and Recall.

25. **Why is overall accuracy alone insufficient?**
    When categories vary in size (e.g., Business `497` vs. Entertainment `362`), high accuracy can mask poor performance on smaller sections. Macro F1 treats all four sections equally.

26. **Why did we add confidence thresholds and an editorial review queue?**
    Newsrooms cannot afford misclassified breaking news. Routing predictions below `80%` confidence, with top-two margin `< 15 pp`, or with `< 2` recognized tokens to editors ensures human oversight on ambiguous stories.

27. **Why can Naive Bayes probabilities be overconfident?**
    Because conditional independence counts correlated words (e.g., `"stock"`, `"market"`, `"shares"`) as independent pieces of evidence, multiplying hundreds of likelihoods pushes `predict_proba` close to `100%` on long articles.

28. **What are the main limitations of our trained model?**
    It is a single-label classifier (cannot natively output two simultaneous sections), was trained on 2004–2005 BBC English news (subject to vocabulary drift), ignores word order/sarcasm, and is not a fact-checker.

29. **Why use Streamlit for the web interface?**
    Streamlit turns Python ML pipelines into clean, interactive multipage web dashboards without separate frontend/backend infrastructure and deploys seamlessly to Streamlit Community Cloud.

30. **How does deployment work on Streamlit Community Cloud?**
    Push the repository (including `app.py`, `pages/`, `src/`, `models/news_classifier.joblib`, `requirements.txt`, and `.streamlit/config.toml`) to GitHub and connect it to Streamlit Community Cloud, which installs `requirements.txt` and serves `app.py`.

31. **How does controlled continuous learning work in NewsClassify AI?**
    Editor approvals and corrections are stored as verified feedback in SQLite. Rather than auto-retraining on every click (which risks contamination), `src/retrain_model.py` validates feedback, deduplicates, trains a candidate, evaluates against the protected test set, and promotes only upon approval.

32. **What future improvements would strengthen NewsClassify AI?**
    Replacing local SQLite with a managed PostgreSQL database for cloud persistence, adding TF-IDF + Logistic Regression or transformer embeddings (e.g., DistilBERT) for deeper semantic context, supporting true multi-label tagging, and adding scheduled vocabulary-drift monitoring.
