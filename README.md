# Smart Fake News Detection Using Natural Language Processing and Machine Learning

## 1. Project Introduction
**Smart Fake News Detection** is an end-to-end Natural Language Processing (NLP) and Machine Learning web application built with Python, NLTK, Scikit-learn, and Streamlit. Given a news headline or article body, the system preprocesses the text, transforms it into TF-IDF features, and classifies its linguistic patterns as **REAL** or **FAKE**, alongside a model confidence score and evaluation dashboard.

## 2. Problem Statement
Digital news and social media allow misinformation to spread rapidly. Manual fact-checking cannot keep pace with high-volume text streams. While automated statistical NLP models cannot replace human fact-checkers, they can provide rapid first-pass linguistic screening by detecting stylistic and lexical patterns associated with fabricated vs. legitimate reporting.

## 3. Objectives
- Build a clean, modular Python NLP pipeline (`src/`) with reproducible random seeds (`42`) and zero hardcoded absolute paths.
- Prevent data leakage by performing stratified train/test splitting before fitting the TF-IDF vectorizer.
- Train and compare **Logistic Regression** and **Multinomial Naive Bayes**, automatically selecting and persisting the best-performing classifier with `joblib`.
- Provide an interactive multi-page Streamlit dashboard (`Home`, `News Prediction`, `Model Performance`, `About Project`) that transparently displays preprocessed text, model score explanations, and fact-checking disclaimers.
- Validate software correctness and model behavior with automated `pytest` unit, integration, and `AppTest` UI tests.

## 4. System Architecture

```text
fake_news_detection/
├── app.py                   # Multi-page Streamlit web dashboard
├── config.py                # Dynamic paths, hyperparameters, random seed (42)
├── pytest.ini               # Pytest configuration
├── requirements.txt         # Project dependencies
├── README.md                # Documentation
├── data/
│   └── fake_news_dataset.csv
├── models/
│   ├── best_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── logistic_regression.joblib
│   ├── multinomial_nb.joblib
│   └── evaluation_metrics.json
├── notebooks/
│   └── exploration.ipynb    # Exploratory Data Analysis notebook
├── reports/
│   ├── test_report.txt
│   ├── model_evaluation.txt
│   ├── confusion_matrix.png
│   └── model_comparison.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # NLP cleaning, tokenization, stopwords, lemmatization
│   ├── data_loader.py           # Public dataset downloader & schema normalizer
│   ├── train.py                 # Stratified split, TF-IDF fit on train, model selection
│   ├── predict.py               # Artifact loading, input validation, inference & disclaimers
│   ├── evaluation.py            # Metrics computation, Seaborn/Matplotlib charts, reports
│   ├── advanced_validation.py   # 5-fold stratified CV, FP/FN analysis, dataset bias
│   ├── explainability.py        # LIME token-level explainability
│   ├── external_evaluation.py   # FakeNewsNet & LIAR cross-domain evaluation
│   └── run_advanced_validation.py # Advanced validation & report orchestrator
└── tests/
    ├── conftest.py              # Automated test_report.txt 
    ├── test_preprocessing.py
    ├── test_data_loader.py
    ├── test_model.py
    ├── test_prediction.py
    ├── test_integration.py
    ├── test_app.py              # Streamlit AppTest UI verification
    ├── test_advanced_validation.py
    ├── test_explainability.py
    └── test_external_evaluation.py
```

### Module Responsibilities
- **`config.py`**: Resolves `PROJECT_ROOT` dynamically with `pathlib.Path` and centralizes model/report paths, TF-IDF settings, label mappings (`0 = FAKE`, `1 = REAL`), and `RANDOM_SEED = 42`.
- **`src/preprocessing.py`**: Implements `TextPreprocessor`, `preprocess_text`, `validate_input_text`, and `ensure_nltk_resources` with offline fallbacks.
- **`src/data_loader.py`**: Downloads and normalizes the public `fake_or_real_news.csv` dataset (and also supports ISOT `Fake.csv` / `True.csv`).
- **`src/train.py`**: Executes an 80/20 stratified split, fits `TfidfVectorizer` strictly on training text, trains both models, compares F1/Accuracy, persists models via `joblib`, and exports evaluation reports.
- **`src/evaluation.py`**: Computes Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report, and Matplotlib/Seaborn plots.
- **`src/predict.py`**: Loads saved artifacts, validates user input, runs preprocessing, returns prediction + confidence score + mandatory explanations/warnings.
- **`app.py`**: Responsive Streamlit dashboard connecting all pages and visualizations.

## 5. Dataset Details and Source
- **Dataset**: George McIntire's public `fake_or_real_news` dataset (hosted via public GitHub mirror `lutzhamel/fake-news`).
- **Total Articles**: 6,335 (3,164 `FAKE` / 3,171 `REAL`, nearly balanced).
- **Split**: 80% Training (`5,068` samples) / 20% Testing (`1,267` samples), stratified by class label.
- **Input Construction**: Combines article `title` and `text` into a unified `content` field; drops empty/corrupted rows and standardizes labels to `0` (`FAKE`) and `1` (`REAL`).

## 6. NLP Methodology
1. **Lowercasing**: Converts all characters to lowercase.
2. **Noise Removal**: Strips URLs, HTML tags, digits, punctuation, and special characters.
3. **Tokenization**: Splits cleaned text into word tokens using NLTK `word_tokenize` (with regex fallback).
4. **Stop-Word Filtering**: Removes standard English stop words and single-character tokens.
5. **Lemmatization**: Reduces tokens to base dictionary forms using NLTK `WordNetLemmatizer` (optional Porter stemming also supported).
6. **TF-IDF Vectorization**: Extracts unigrams and bigrams (`ngram_range=(1, 2)`, `max_features=15000`, `sublinear_tf=True`), fitted **only** on training data to prevent data leakage.

## 7. Machine Learning Algorithms
1. **Logistic Regression**: Linear discriminative classifier well-suited for high-dimensional sparse TF-IDF vectors (`max_iter=1000`, `random_state=42`).
2. **Multinomial Naive Bayes**: Probabilistic generative baseline tailored to word-frequency and TF-IDF text features (`alpha=0.5`).

## 8. Installation Instructions (macOS)

Open **Terminal** (or the integrated terminal in **VS Code**) inside the `fake_news_detection` directory:

```bash
cd fake_news_detection
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Execution Instructions (Terminal & VS Code)

### Step 1: Train Models & Generate Evaluation Reports
```bash
python -m src.train
```
This downloads the public dataset (if not already present), ensures NLTK corpora are installed, trains both models, saves `.joblib` artifacts in `models/`, and writes `reports/model_evaluation.txt`, `reports/confusion_matrix.png`, and `reports/model_comparison.png`.

### Step 2: Run Advanced Validation & Explainability (Optional / Research Suite)
```bash
python -m src.run_advanced_validation --auto-download-external
```
This runs 5-fold stratified cross-validation (per-fold TF-IDF fitting), false-positive/false-negative error analysis, dataset bias diagnostics, LIME local explanations, and external dataset validation (`FakeNewsNet` PolitiFact & `LIAR`), saving charts and `advanced_evaluation_report.md` inside `reports/advanced_evaluation/`.

### Step 3: Run the Streamlit Web Application
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

### Running in VS Code
1. Open the `fake_news_detection` folder in VS Code (`File > Open Folder...`).
2. Select the `.venv` Python interpreter (`Cmd + Shift + P` -> `Python: Select Interpreter` -> `./.venv/bin/python`).
3. Open the integrated terminal (`Ctrl + ~`) and run `python -m src.train` followed by `streamlit run app.py`.

## 10. Testing & Quality Assurance Commands

Run all unit, model, integration, and Streamlit `AppTest` tests:
```bash
pytest -v
```

Run tests with code coverage report (generates `htmlcov/index.html` and updates `reports/test_report.txt`):
```bash
pytest --cov=src --cov-report=html
```

## 11. Results and Limitations

### Observed Model Results (Test Set: 1,267 Articles)
| Model | Accuracy | Precision | Recall | F1-Score | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **92.90%** | **92.96%** | **92.90%** | **92.89%** | **Yes** |
| Multinomial Naive Bayes | 90.29% | 90.43% | 90.29% | 90.28% | No |

### Limitations & Responsible Use
- **Not Fact-Checking**: The model evaluates statistical TF-IDF word/phrase patterns rather than factual truth or external evidence.
- **Confidence Score Caveat**: The confidence score is a classifier probability estimate (`predict_proba`) on learned training patterns, **not** a verified probability that a claim is true or false.
- **Temporal & Domain Shift**: News vocabulary evolves continuously; articles from unfamiliar domains, satire, or short headlines with minimal context may yield lower reliability.
## 12. Dataset Attribution

### 12.1 Primary Training Dataset

- **Dataset:** `fake_or_real_news`
- **Original Author:** George McIntire
- **Source:** `lutzhamel/fake-news` (GitHub mirror)
- **Purpose:** Used as the primary training corpus for developing and evaluating the fake news detection models in this project.
- **Usage:** Academic, educational, and NLP research purposes.

### 12.2 External Evaluation Benchmarks

The following publicly available datasets are referenced as external benchmarks for evaluating model performance and generalization:

- **FakeNewsNet (PolitiFact Subset):** Introduced by Shu et al. and available through the `KaiDMML/FakeNewsNet` GitHub repository. The repository specifies Apache License 2.0; however, dataset content may have separate usage restrictions. The dataset is referenced for academic research and benchmarking.
- **LIAR Dataset:** Introduced by Wang (ACL 2017) and available through the `thiagorainmaker77/liar_dataset` repository. It is used as an academic benchmark for research on fake news and political claim classification..
