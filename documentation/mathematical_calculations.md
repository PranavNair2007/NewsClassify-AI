# Mathematical Foundations & Mandatory Worked Example

> **Important Distinction:** The worked example below uses simplified illustrative corpus counts to demonstrate Multinomial Naive Bayes arithmetic step by step. All production predictions and evaluation metrics reported elsewhere in NewsClassify AI come from the actual BBC News model trained on `1,217` training articles (`15,000` n-gram features, $\alpha = 0.1$).

---

## 1. Bayes' Theorem for Multi-Class Text Classification

Given a news document $D$ and candidate section $C \in \{\text{Politics}, \text{Sports}, \text{Business}, \text{Entertainment}\}$:

$$P(C \mid D) = \frac{P(D \mid C) \times P(C)}{P(D)}$$

- **$P(C \mid D)$ (Posterior Probability):** Probability that document $D$ belongs to category $C$.
- **$P(D \mid C)$ (Likelihood):** Probability of observing document $D$'s word counts in category $C$.
- **$P(C)$ (Class Prior):** Proportion of training articles belonging to category $C$:
  $$P(C) = \frac{\text{Number of training articles in } C}{\text{Total training articles}}$$
- **$P(D)$ (Evidence):** Constant across all categories for a given document $D$, used for normalization.

### Naive Conditional Independence Assumption & Log-Space Computation

Assuming word occurrences $w_1, \dots, w_n$ are conditionally independent given category $C$:

$$P(D \mid C) \propto \prod_{i=1}^{n} P(w_i \mid C)^{f_i}$$

where $f_i$ is the frequency of word $w_i$ in $D$. To prevent floating-point underflow on long articles (where hundreds of small probabilities multiply toward zero), `MultinomialNB` sums logarithms:

$$\log P(C \mid D) \propto \log P(C) + \sum_{i=1}^{n} f_i \log P(w_i \mid C)$$

### Laplace (Additive) Smoothing

$$P(w \mid C) = \frac{\text{Count}(w, C) + \alpha}{\text{Total words in } C + \alpha \times |V|}$$

---

## 2. Mandatory Worked Example: `"Cricket team wins"`

### Given Illustrative Corpus Parameters
- Sports articles: $60$, Politics articles: $40$ $\implies$ Total articles $= 100$
- Vocabulary size $|V| = 10$
- Total Sports word occurrences $= 100$
- Total Politics word occurrences $= 80$
- Laplace smoothing parameter $\alpha = 1$

| Word | Sports Count | Politics Count |
|---|---:|---:|
| `cricket` | 20 | 0 |
| `team` | 15 | 2 |
| `wins` | 10 | 1 |

### Step 1: Class Priors

$$P(\text{Sports}) = \frac{60}{100} = 0.6 \qquad P(\text{Politics}) = \frac{40}{100} = 0.4$$

### Step 2: Smoothed Word Likelihoods ($\alpha = 1$)

- **Sports denominators:** $100 + 1 \times 10 = 110$
  - $P(\text{cricket} \mid \text{Sports}) = \frac{20 + 1}{110} = \frac{21}{110} \approx 0.190909$
  - $P(\text{team} \mid \text{Sports}) = \frac{15 + 1}{110} = \frac{16}{110} \approx 0.145455$
  - $P(\text{wins} \mid \text{Sports}) = \frac{10 + 1}{110} = \frac{11}{110} = 0.100000$
- **Politics denominators:** $80 + 1 \times 10 = 90$
  - $P(\text{cricket} \mid \text{Politics}) = \frac{0 + 1}{90} = \frac{1}{90} \approx 0.011111$
  - $P(\text{team} \mid \text{Politics}) = \frac{2 + 1}{90} = \frac{3}{90} \approx 0.033333$
  - $P(\text{wins} \mid \text{Politics}) = \frac{1 + 1}{90} = \frac{2}{90} \approx 0.022222$

### Step 3: Unnormalized Category Scores

$$\text{Sports Score} = 0.6 \times \frac{21}{110} \times \frac{16}{110} \times \frac{11}{110} = \frac{2217.6}{1,331,000} \approx 0.0016661157$$

$$\text{Politics Score} = 0.4 \times \frac{1}{90} \times \frac{3}{90} \times \frac{2}{90} = \frac{2.4}{729,000} \approx 0.0000032922$$

### Step 4: Normalization & Final Percentages

$$\text{Total Score} = 0.0016661157 + 0.0000032922 = 0.0016694079$$

- $P(\text{Sports} \mid D) = \frac{0.0016661157}{0.0016694079} \times 100\% = \mathbf{99.8028\%}$
- $P(\text{Politics} \mid D) = \frac{0.0000032922}{0.0016694079} \times 100\% = \mathbf{0.1972\%}$

**Conclusion:** **Sports** is the predicted category because all three words occur far more frequently in Sports articles, yielding a posterior score ~506 times larger than Politics.

---

## 3. Zero-Frequency Problem & Out-of-Vocabulary Words

1. **Without Smoothing ($\alpha = 0$):** Because `cricket` has $0$ occurrences in Politics, $P(\text{cricket} \mid \text{Politics}) = 0/80 = 0$. Multiplying by zero forces the entire unsmoothed Politics Score to **0.0**, completely erasing evidence from `team` ($2$) and `wins` ($1$).
2. **Known Vocabulary Word Absent in One Class vs. Unknown OOV Word:**
   - **Present in global vocabulary, absent in class $C$:** Handled cleanly by Laplace smoothing ($\alpha > 0$).
   - **Completely absent from the entire training vocabulary (OOV):** `CountVectorizer` ignores unknown tokens at inference time because they have no column in the learned feature matrix. Therefore, NewsClassify AI pairs the classifier with a **vocabulary-coverage check** that flags inputs containing zero or very few recognized tokens for manual editorial review.
