"""
Configuration module for Smart Fake News Detection.
All paths are resolved dynamically relative to PROJECT_ROOT (no hardcoded absolute paths).
"""

from pathlib import Path

# Project root resolved dynamically from this file's location
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Subdirectories
DATA_DIR: Path = PROJECT_ROOT / "data"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ADVANCED_REPORTS_DIR: Path = REPORTS_DIR / "advanced_evaluation"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Dataset paths
# Supports both a single unified CSV (news.csv) or standard ISOT Fake.csv + True.csv
DEFAULT_DATASET_PATH: Path = DATA_DIR / "fake_news_dataset.csv"
FAKE_CSV_PATH: Path = DATA_DIR / "Fake.csv"
TRUE_CSV_PATH: Path = DATA_DIR / "True.csv"

# Saved model & vectorizer paths
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH: Path = MODELS_DIR / "tfidf_vectorizer.joblib"
LR_MODEL_PATH: Path = MODELS_DIR / "logistic_regression.joblib"
NB_MODEL_PATH: Path = MODELS_DIR / "multinomial_nb.joblib"
METRICS_PATH: Path = MODELS_DIR / "evaluation_metrics.json"

# Report output paths
TEST_REPORT_PATH: Path = REPORTS_DIR / "test_report.txt"
MODEL_EVALUATION_REPORT_PATH: Path = REPORTS_DIR / "model_evaluation.txt"
CONFUSION_MATRIX_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_CHART_PATH: Path = REPORTS_DIR / "model_comparison.png"
ADVANCED_METRICS_PATH: Path = ADVANCED_REPORTS_DIR / "advanced_metrics.json"
ADVANCED_REPORT_PATH: Path = ADVANCED_REPORTS_DIR / "advanced_evaluation_report.md"

# Reproducibility and ML parameters
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# TF-IDF Vectorizer settings
TFIDF_MAX_FEATURES: int = 15000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_MIN_DF: int = 2
TFIDF_MAX_DF: float = 0.95

# Label mapping: 0 = FAKE, 1 = REAL
LABEL_MAP: dict[int, str] = {0: "FAKE", 1: "REAL"}
REVERSE_LABEL_MAP: dict[str, int] = {"FAKE": 0, "REAL": 1}

# Text validation constraints
MIN_INPUT_LENGTH: int = 1
MIN_MEANINGFUL_CHARS: int = 3
