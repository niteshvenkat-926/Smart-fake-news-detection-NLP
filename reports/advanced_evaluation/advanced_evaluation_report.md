# Smart Fake News Detection — Advanced Validation & Research Report

**Generated At:** 2026-12-13 18:32:28 UTC  
**Random Seed:** `42` | **Cross-Validation:** `5-Fold Stratified` | **Total Internal Corpus:** `6,335` articles

---

## 1. 5-Fold Stratified Cross-Validation (Zero Data Leakage)

In each fold, `TfidfVectorizer` was fitted strictly on the 4 training folds and applied to the held-out validation fold.

| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | Weighted F1 (Mean ± Std) | Macro F1 (Mean ± Std) | ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9255 ± 0.0044 | 0.9262 ± 0.0051 | 0.9255 ± 0.0044 | 0.9255 ± 0.0044 | 0.9255 ± 0.0044 | 0.9814 ± 0.0035 |
| **Multinomial Naive Bayes** | 0.9036 ± 0.0104 | 0.9047 ± 0.0100 | 0.9036 ± 0.0104 | 0.9035 ± 0.0104 | 0.9035 ± 0.0104 | 0.9642 ± 0.0064 |

### Out-of-Fold Classification Reports (Both Classes)

#### Logistic Regression (5-Fold OOF, N=6,335)
```text
              precision    recall  f1-score   support

        FAKE       0.91      0.94      0.93      3164
        REAL       0.94      0.91      0.92      3171

    accuracy                           0.93      6335
   macro avg       0.93      0.93      0.93      6335
weighted avg       0.93      0.93      0.93      6335
```
OOF Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[2979, 185], [287, 2884]]`

#### Multinomial Naive Bayes (5-Fold OOF, N=6,335)
```text
              precision    recall  f1-score   support

        FAKE       0.89      0.93      0.91      3164
        REAL       0.92      0.88      0.90      3171

    accuracy                           0.90      6335
   macro avg       0.90      0.90      0.90      6335
weighted avg       0.90      0.90      0.90      6335
```
OOF Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[2930, 234], [377, 2794]]`

---

## 2. Hold-Out Test Split (80/20 Stratified) & Per-Class Reports

### Logistic Regression (Hold-Out N=1,267)
- **Accuracy:** 0.9290 | **Weighted F1:** 0.9289
- **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[600, 33], [57, 577]]`
```text
              precision    recall  f1-score   support

        FAKE       0.91      0.95      0.93       633
        REAL       0.95      0.91      0.93       634

    accuracy                           0.93      1267
   macro avg       0.93      0.93      0.93      1267
weighted avg       0.93      0.93      0.93      1267
```

### Multinomial Naive Bayes (Hold-Out N=1,267)
- **Accuracy:** 0.9029 | **Weighted F1:** 0.9028
- **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[590, 43], [80, 554]]`
```text
              precision    recall  f1-score   support

        FAKE       0.88      0.93      0.91       633
        REAL       0.93      0.87      0.90       634

    accuracy                           0.90      1267
   macro avg       0.90      0.90      0.90      1267
weighted avg       0.90      0.90      0.90      1267
```

---

## 3. False-Positive & False-Negative Error Analysis

### Logistic Regression
- **Counts:** TP=577, TN=600, **FP=33**, **FN=57** (Total Errors=90, Error Rate=7.10%)
- **False Positive Rate (FAKE predicted as REAL):** 5.21%
- **False Negative Rate (REAL predicted as FAKE):** 8.99%
- **FP Confidence:** Mean=0.6221, Max=0.9391, High-Confidence Errors (≥0.75)=3
- **FN Confidence:** Mean=0.6118, Max=0.8728, High-Confidence Errors (≥0.75)=2
- **Mean Word Count:** TP=899.1, TN=655.0, FP=573.5, FN=570.9
- **Top Terms in FP Articles:** trump (169), clinton (128), state (93), said (86), president (79), obama (74), republican (69), hillary (65), would (55), democrat (53)
- **Top Terms in FN Articles:** trump (182), people (118), one (115), clinton (92), say (90), state (88), like (80), make (77), said (76), u (68)

**Representative High-Confidence False Positives (Actual: FAKE, Predicted: REAL):**
1. *(Conf=93.91%, Words=595)* "Christie Lost Republicans The 2012 Election. He May Be Losing Them The 2016 Election, Too. Christie Lost Republicans The 2012 Election. He May Be Losing Them The 2016 Election, Too. By: Ben Shapiro November 4, 2016 Ambition can be dangerous. Not just for th..."
1. *(Conf=88.05%, Words=801)* "Donald Trump Elected 45th President Of The United States Via AP : Donald Trump was elected America’s 45th president Tuesday, an astonishing victory for a celebrity businessman and political novice who capitalized on voters’ economic anxieties, took advantag..."
1. *(Conf=87.77%, Words=1404)* "Gauis Publius: TPP Has Picked Up a Powerful Enemy — Black Lives Matter Mark Warner, Virginia Ron Wyden, Oregon In both houses of Congress, these were the barest of margins — 218 Yes votes in the House and 60 Yes votes in the Senate, in each case exactly the..."

**Representative High-Confidence False Negatives (Actual: REAL, Predicted: FAKE):**
1. *(Conf=87.28%, Words=282)* "TRUMP CALLED IT MONTHS AGO: Anthony Weiner threatens national security The FBI announced Friday it had uncovered news emails related to its investigation of former secretary of state Hillary Clinton‘s handling of classified information while conducting a se..."
1. *(Conf=78.76%, Words=181)* "Do Trump's Groping, Clinton's Lying, &amp; Johnson's Honesty Disqualify Them from the Presidency? "It's like we're testing the proposition that candidates themselves don't matter, that the only thing that matters is their party affiliation. We're offering u..."
1. *(Conf=74.36%, Words=179)* "Many Clinton charity donors also got State Department awards under Hillary Twenty-two of the 37 corporations nominated for a prestigious State Department award — and six of the eight ultimate winners — while Hillary Clinton was Secretary of State were also ..."

### Multinomial Naive Bayes
- **Counts:** TP=554, TN=590, **FP=43**, **FN=80** (Total Errors=123, Error Rate=9.71%)
- **False Positive Rate (FAKE predicted as REAL):** 6.79%
- **False Negative Rate (REAL predicted as FAKE):** 12.62%
- **FP Confidence:** Mean=0.7315, Max=0.9972, High-Confidence Errors (≥0.75)=19
- **FN Confidence:** Mean=0.6905, Max=0.9837, High-Confidence Errors (≥0.75)=26
- **Mean Word Count:** TP=839.7, TN=663.5, FP=475.7, FN=1076.6
- **Top Terms in FP Articles:** trump (216), clinton (151), state (99), hillary (91), said (84), republican (81), election (69), president (68), obama (65), donald (65)
- **Top Terms in FN Articles:** said (401), one (275), people (265), clinton (256), state (202), black (177), would (176), trump (176), year (165), say (164)

**Representative High-Confidence False Positives (Actual: FAKE, Predicted: REAL):**
1. *(Conf=99.72%, Words=595)* "Christie Lost Republicans The 2012 Election. He May Be Losing Them The 2016 Election, Too. Christie Lost Republicans The 2012 Election. He May Be Losing Them The 2016 Election, Too. By: Ben Shapiro November 4, 2016 Ambition can be dangerous. Not just for th..."
1. *(Conf=99.25%, Words=306)* "8 POINTS VANISH IN 4 DAYS Home › POLITICS | US NEWS › 8 POINTS VANISH IN 4 DAYS 8 POINTS VANISH IN 4 DAYS 0 SHARES [10/28/16] Donald Trump has gained on Hillary Clinton during the past week, according to a new Washington Post-ABC News tracking poll , solidi..."
1. *(Conf=98.70%, Words=801)* "Donald Trump Elected 45th President Of The United States Via AP : Donald Trump was elected America’s 45th president Tuesday, an astonishing victory for a celebrity businessman and political novice who capitalized on voters’ economic anxieties, took advantag..."

**Representative High-Confidence False Negatives (Actual: REAL, Predicted: FAKE):**
1. *(Conf=98.37%, Words=282)* "TRUMP CALLED IT MONTHS AGO: Anthony Weiner threatens national security The FBI announced Friday it had uncovered news emails related to its investigation of former secretary of state Hillary Clinton‘s handling of classified information while conducting a se..."
1. *(Conf=93.67%, Words=1981)* "The plight of the bitter nerd: Why so many awkward, shy guys end up hating feminism It sounds corny to say it like that, but I don’t know how to say it and be believed. I know that because, having experienced this emotion from the inside for most of my life..."
1. *(Conf=89.27%, Words=1205)* "Cuba has a possible lung cancer vaccine that America can now test The United States and Cuba have taken major steps to end their 50 years of hostility, and some researchers think Americans could reap an unexpected benefit: better access to Cuban medical inn..."

---

## 4. Independent External Dataset Evaluation (Cross-Domain Generalization)

| External Benchmark | Samples (FAKE / REAL) | Avg Words | OOV Token Rate | Model | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **FakeNewsNet (PolitiFact)** | 1051 (431/620) | 9.5 | 10.93% | Logistic Regression | 0.5005 | 0.7070 | 0.5005 | 0.4247 | 0.7010 |
| **FakeNewsNet (PolitiFact)** | 1051 (431/620) | 9.5 | 10.93% | Multinomial Naive Bayes | 0.6927 | 0.7003 | 0.6927 | 0.6947 | 0.7621 |
| **LIAR (Binary Test)** | 790 (341/449) | 18.03 | 7.08% | Logistic Regression | 0.4595 | 0.5208 | 0.4595 | 0.3956 | 0.4923 |
| **LIAR (Binary Test)** | 790 (341/449) | 18.03 | 7.08% | Multinomial Naive Bayes | 0.5418 | 0.5249 | 0.5418 | 0.5233 | 0.5098 |

### External Classification Reports — FakeNewsNet (PolitiFact)
- **Zero-vocab-overlap documents:** 6 (0.57%)
#### Logistic Regression
```text
              precision    recall  f1-score   support

        FAKE       0.45      0.97      0.61       431
        REAL       0.89      0.18      0.29       620

    accuracy                           0.50      1051
   macro avg       0.67      0.57      0.45      1051
weighted avg       0.71      0.50      0.42      1051
```
Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[417, 14], [511, 109]]`

#### Multinomial Naive Bayes
```text
              precision    recall  f1-score   support

        FAKE       0.61      0.69      0.65       431
        REAL       0.76      0.70      0.73       620

    accuracy                           0.69      1051
   macro avg       0.69      0.69      0.69      1051
weighted avg       0.70      0.69      0.69      1051
```
Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[296, 135], [188, 432]]`

### External Classification Reports — LIAR (Binary Test)
- **Zero-vocab-overlap documents:** 0 (0.0%)
#### Logistic Regression
```text
              precision    recall  f1-score   support

        FAKE       0.44      0.84      0.57       341
        REAL       0.59      0.17      0.26       449

    accuracy                           0.46       790
   macro avg       0.51      0.51      0.42       790
weighted avg       0.52      0.46      0.40       790
```
Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[288, 53], [374, 75]]`

#### Multinomial Naive Bayes
```text
              precision    recall  f1-score   support

        FAKE       0.45      0.31      0.37       341
        REAL       0.58      0.72      0.64       449

    accuracy                           0.54       790
   macro avg       0.52      0.51      0.50       790
weighted avg       0.52      0.54      0.52       790
```
Confusion Matrix `[[TN, FP], [FN, TP]]`: `[[106, 235], [127, 322]]`

---

## 5. LIME Local Explainability Findings

LIME (`LimeTextExplainer`) perturbed representative True Positive, True Negative, False Positive, and False Negative articles from the hold-out test split. Positive weights push toward **REAL**, negative weights push toward **FAKE**.

- **True Positive (REAL) (Logistic Regression)** — Actual: `REAL`, Pred: `REAL` (FAKE=0.69%, REAL=99.31%) | Top tokens: `first` (+0.018), `though` (+0.017), `estate` (+0.017), `hinder` (+0.016), `anxiously` (+0.016), `on` (+0.015)
- **True Positive (REAL) (Multinomial Naive Bayes)** — Actual: `REAL`, Pred: `REAL` (FAKE=0.00%, REAL=100.00%) | Top tokens: `d` (+0.002), `though` (+0.002), `polling` (+0.001), `well` (+0.001), `sprint` (+0.001), `group` (+0.001)
- **True Negative (FAKE) (Logistic Regression)** — Actual: `FAKE`, Pred: `FAKE` (FAKE=97.92%, REAL=2.08%) | Top tokens: `October` (-0.030), `article` (-0.022), `WikiLeaks` (-0.018), `Podesta` (-0.017), `Russia` (-0.014), `Share` (-0.011)
- **True Negative (FAKE) (Multinomial Naive Bayes)** — Actual: `FAKE`, Pred: `FAKE` (FAKE=96.97%, REAL=3.03%) | Top tokens: `WikiLeaks` (-0.093), `Podesta` (-0.080), `article` (-0.046), `Emails` (-0.031), `October` (-0.029), `Share` (-0.027)
- **False Positive (FAKE→REAL) (Logistic Regression)** — Actual: `FAKE`, Pred: `REAL` (FAKE=6.09%, REAL=93.91%) | Top tokens: `Republican` (+0.068), `handily` (+0.037), `Now` (+0.031), `rejected` (+0.030), `love` (+0.026), `Clinton` (+0.024)
- **False Positive (FAKE→REAL) (Multinomial Naive Bayes)** — Actual: `FAKE`, Pred: `REAL` (FAKE=0.28%, REAL=99.72%) | Top tokens: `out` (+0.014), `just` (+0.011), `Clinton` (+0.010), `rejected` (+0.008), `love` (+0.008), `politics` (+0.008)
- **False Negative (REAL→FAKE) (Logistic Regression)** — Actual: `REAL`, Pred: `FAKE` (FAKE=87.28%, REAL=12.72%) | Top tokens: `Hillary` (-0.043), `Weiner` (-0.042), `Huma` (-0.030), `FBI` (-0.029), `said` (+0.025), `security` (+0.022)
- **False Negative (REAL→FAKE) (Multinomial Naive Bayes)** — Actual: `REAL`, Pred: `FAKE` (FAKE=98.37%, REAL=1.63%) | Top tokens: `Weiner` (-0.066), `Huma` (-0.051), `Anthony` (-0.043), `Abedin` (-0.040), `sexting` (-0.021), `information` (-0.014)

---

## 6. Dataset Bias & Scientific Limitations

### Observed Structural Biases in Training Corpus (`fake_or_real_news.csv`)
- **Article Length Disparity:** `REAL` articles average **883.12** words (median 782.0), whereas `FAKE` articles average **690.26** words (median 433.0).
- **Short-Text Skew:** `343` FAKE articles vs. `285` REAL articles are under 100 words.
- **Publisher, Political & Temporal Shortcut Artifacts:** Lexical cues strongly reflect 2015–2016 US election coverage and publisher formatting rather than universal factual veracity:

| Probe Token | FAKE Prevalence (%) | REAL Prevalence (%) | Abs Difference (%) |
| :--- | :---: | :---: | :---: |
| `republican` | 14.73% | 50.14% | 35.41% |
| `gop` | 4.74% | 33.46% | 28.72% |
| `said` | 46.46% | 75.12% | 28.66% |
| `2016` | 51.36% | 23.05% | 28.31% |
| `obama` | 18.93% | 47.08% | 28.15% |
| `october` | 26.90% | 6.18% | 20.72% |
| `washington` | 16.88% | 35.64% | 18.76% |
| `share` | 20.70% | 9.52% | 11.18% |
| `source` | 15.52% | 6.09% | 9.43% |
| `november` | 21.18% | 12.61% | 8.56% |

### Top Discriminative Features (Global)
- **Logistic Regression → REAL:** `said` (+3.71), `republican` (+2.97), `gop` (+2.77), `obama` (+2.58), `candidate` (+2.22), `conservative` (+2.21), `president` (+2.20), `cruz` (+2.15)
- **Logistic Regression → FAKE:** `october` (-4.43), `november` (-2.76), `article` (-2.70), `share` (-2.67), `hillary` (-2.53), `source` (-2.31), `russia` (-2.14), `election` (-2.11)
- **Multinomial NB → REAL:** `front runner` (+2.99), `rubio` (+2.98), `cruz` (+2.92), `pushing tax` (+2.87), `obamacare pushing` (+2.87), `dismantling obamacare` (+2.87), `early list` (+2.87), `rule dismantling` (+2.87)
- **Multinomial NB → FAKE:** `standing rock` (-2.85), `pic` (-2.64), `weiner` (-2.60), `swipe left` (-2.59), `rt` (-2.58), `dakota access` (-2.57), `pic twitter` (-2.56), `ru` (-2.52)

### Key Research Limitations
1. **Domain & Length Shift:** As confirmed by the external benchmark drop (FakeNewsNet PolitiFact headlines and LIAR political claims), bag-of-words TF-IDF models trained on long 2016 political articles degrade sharply on short out-of-domain headlines/claims with higher OOV rates.
2. **Stylistic Proxy vs. Fact-Checking:** Classifiers learn editorial style and topic correlations (e.g., campaign reporting vs. hyperbolic blog phrasing), not claim verification against knowledge graphs or primary evidence.
3. **Temporal Drift:** Language patterns from the 2016 election cycle (e.g., `2016`, `october`, candidate names) do not generalize cleanly to future news events without continuous retraining.
