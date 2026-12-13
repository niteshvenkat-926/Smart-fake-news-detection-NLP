"""
Model Training Pipeline for Smart Fake News Detection.

Loads the dataset, performs stratified train/test splitting, applies NLP
preprocessing, fits TF-IDF vectorization strictly on the training split
(preventing data leakage), trains Logistic Regression and Multinomial Naive Bayes,
selects the best-performing model, and persists artifacts with Joblib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from config import (
    BEST_MODEL_PATH,
    CONFUSION_MATRIX_PATH,
    LR_MODEL_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_CHART_PATH,
    MODEL_EVALUATION_REPORT_PATH,
    MODELS_DIR,
    NB_MODEL_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_SIZE,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    VECTORIZER_PATH,
)
from src.data_loader import get_dataset_summary, load_dataset
from src.evaluation import compute_metrics, save_evaluation_report
from src.preprocessing import TextPreprocessor, ensure_nltk_resources


def build_tfidf_vectorizer(
    max_features: int = TFIDF_MAX_FEATURES,
    ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
    min_df: int = TFIDF_MIN_DF,
    max_df: float = TFIDF_MAX_DF,
) -> TfidfVectorizer:
    """Create a configured TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )


def train_and_evaluate(
    dataset_path: Path | str | None = None,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    auto_download: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    max_features: int = TFIDF_MAX_FEATURES,
    min_df: int = TFIDF_MIN_DF,
) -> dict[str, Any]:
    """
    Execute the complete training, evaluation, and artifact-saving pipeline.

    Returns:
        Dictionary containing metrics for both models, best model name,
        dataset summary, and artifact file paths.
    """
    ensure_nltk_resources(download_if_missing=True)

    df = load_dataset(dataset_path=dataset_path, auto_download=auto_download)
    dataset_summary = get_dataset_summary(df)

    # Preprocess article texts
    preprocessor = TextPreprocessor()
    cleaned_series = df["content"].apply(preprocessor.preprocess)

    # Filter out rows that became empty after preprocessing
    valid_mask = cleaned_series.str.len() > 0
    df = df.loc[valid_mask].reset_index(drop=True)
    X_text = cleaned_series.loc[valid_mask].reset_index(drop=True)
    y = df["label"].astype(int).reset_index(drop=True)

    # Stratified train/test split BEFORE fitting TF-IDF to prevent data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit TF-IDF strictly on training data, then transform test data
    effective_min_df = min_df if len(X_train_raw) >= 20 else 1
    vectorizer = build_tfidf_vectorizer(
        max_features=max_features,
        min_df=effective_min_df,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_raw)
    X_test_tfidf = vectorizer.transform(X_test_raw)

    # Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    }

    metrics_by_model: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for name, clf in models.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)
        metrics_by_model[name] = compute_metrics(y_test, y_pred)
        trained_models[name] = clf

    # Select best model by F1-score, using accuracy as tie-breaker
    best_model_name = max(
        metrics_by_model.keys(),
        key=lambda m: (
            metrics_by_model[m]["f1_score"],
            metrics_by_model[m]["accuracy"],
        ),
    )
    best_model = trained_models[best_model_name]

    # Persist artifacts
    models_out = Path(models_dir)
    models_out.mkdir(parents=True, exist_ok=True)

    best_model_path = (
        BEST_MODEL_PATH if models_out == MODELS_DIR else models_out / "best_model.joblib"
    )
    vectorizer_path = (
        VECTORIZER_PATH if models_out == MODELS_DIR else models_out / "tfidf_vectorizer.joblib"
    )
    lr_path = (
        LR_MODEL_PATH if models_out == MODELS_DIR else models_out / "logistic_regression.joblib"
    )
    nb_path = (
        NB_MODEL_PATH if models_out == MODELS_DIR else models_out / "multinomial_nb.joblib"
    )
    metrics_path = (
        METRICS_PATH if models_out == MODELS_DIR else models_out / "evaluation_metrics.json"
    )

    joblib.dump(best_model, best_model_path)
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(trained_models["Logistic Regression"], lr_path)
    joblib.dump(trained_models["Multinomial Naive Bayes"], nb_path)

    dataset_info = {
        **dataset_summary,
        "train_samples": int(len(X_train_raw)),
        "test_samples": int(len(X_test_raw)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
    }

    metadata_payload = {
        "best_model_name": best_model_name,
        "random_seed": random_state,
        "test_size": test_size,
        "dataset_info": dataset_info,
        "models": metrics_by_model,
    }
    metrics_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Save reports and plots
    reports_out = Path(reports_dir)
    reports_out.mkdir(parents=True, exist_ok=True)
    eval_report_path = (
        MODEL_EVALUATION_REPORT_PATH
        if reports_out == REPORTS_DIR
        else reports_out / "model_evaluation.txt"
    )
    cm_path = (
        CONFUSION_MATRIX_PATH
        if reports_out == REPORTS_DIR
        else reports_out / "confusion_matrix.png"
    )
    cmp_path = (
        MODEL_COMPARISON_CHART_PATH
        if reports_out == REPORTS_DIR
        else reports_out / "model_comparison.png"
    )

    save_evaluation_report(
        metrics_by_model=metrics_by_model,
        best_model_name=best_model_name,
        dataset_info=dataset_info,
        report_path=eval_report_path,
        cm_path=cm_path,
        comparison_path=cmp_path,
    )

    return {
        "best_model_name": best_model_name,
        "metrics": metrics_by_model,
        "dataset_info": dataset_info,
        "artifacts": {
            "best_model": str(best_model_path),
            "vectorizer": str(vectorizer_path),
            "logistic_regression": str(lr_path),
            "multinomial_nb": str(nb_path),
            "metrics_json": str(metrics_path),
            "evaluation_report": str(eval_report_path),
            "confusion_matrix": str(cm_path),
            "model_comparison": str(cmp_path),
        },
    }


def main() -> None:
    """CLI entrypoint for training models."""
    parser = argparse.ArgumentParser(
        description="Train Fake News Detection models (Logistic Regression & Naive Bayes)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to a CSV dataset file.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic dataset download if local CSV is missing.",
    )
    args = parser.parse_args()

    result = train_and_evaluate(
        dataset_path=args.dataset,
        auto_download=not args.no_download,
    )
    print(f"Training complete. Best model: {result['best_model_name']}")
    for model_name, m in result["metrics"].items():
        print(
            f"  - {model_name}: Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, F1={m['f1_score']:.4f}"
        )


if __name__ == "__main__":
    main()
