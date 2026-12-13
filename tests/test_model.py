"""Model and vectorization tests for Logistic Regression, Multinomial NB, and evaluation metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.evaluation import compute_metrics, plot_confusion_matrix, plot_model_comparison
from src.train import build_tfidf_vectorizer, train_and_evaluate


def _build_synthetic_corpus(n_per_class: int = 30) -> pd.DataFrame:
    """Create a synthetic labeled corpus for deterministic model testing."""
    real_samples = [
        f"reuters federal reserve officials report quarterly economic inflation policy {i}"
        for i in range(n_per_class)
    ]
    fake_samples = [
        f"shocking secret miracle cure conspiracy hidden truth viral hoax {i}"
        for i in range(n_per_class)
    ]
    return pd.DataFrame(
        {
            "title": ["News Report"] * (2 * n_per_class),
            "text": real_samples + fake_samples,
            "label": ["REAL"] * n_per_class + ["FAKE"] * n_per_class,
        }
    )


class TestVectorizationAndModels:
    """Tests for TF-IDF leakage prevention, stratified splitting, and metrics."""

    def test_tfidf_fit_only_on_training_split_no_leakage(self):
        train_texts = [
            "central bank policy interest rate",
            "miracle secret cure hoax",
        ]
        test_only_token = "xylophoneuniquetesttoken"
        test_texts = [f"report includes {test_only_token} policy"]

        vectorizer = build_tfidf_vectorizer(min_df=1)
        X_train = vectorizer.fit_transform(train_texts)
        X_test = vectorizer.transform(test_texts)

        assert X_train.shape[0] == 2
        assert X_test.shape[0] == 1
        assert test_only_token not in vectorizer.vocabulary_

    def test_stratified_split_preserves_class_balance(self):
        df = _build_synthetic_corpus(n_per_class=25)
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"],
            df["label"],
            test_size=0.2,
            random_state=42,
            stratify=df["label"],
        )
        assert len(X_train) == 40
        assert len(X_test) == 10
        assert (y_test == "REAL").sum() == 5
        assert (y_test == "FAKE").sum() == 5

    def test_both_models_train_and_produce_valid_evaluation_metrics(self):
        df = _build_synthetic_corpus(n_per_class=30)
        y = (df["label"] == "REAL").astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], y, test_size=0.2, random_state=42, stratify=y
        )

        vec = TfidfVectorizer(min_df=1)
        X_train_vec = vec.fit_transform(X_train)
        X_test_vec = vec.transform(X_test)

        for clf in (
            LogisticRegression(max_iter=500, random_state=42),
            MultinomialNB(),
        ):
            clf.fit(X_train_vec, y_train)
            preds = clf.predict(X_test_vec)
            metrics = compute_metrics(y_test, preds)

            assert 0.0 <= metrics["accuracy"] <= 1.0
            assert 0.0 <= metrics["precision"] <= 1.0
            assert 0.0 <= metrics["recall"] <= 1.0
            assert 0.0 <= metrics["f1_score"] <= 1.0
            cm = np.asarray(metrics["confusion_matrix"])
            assert cm.shape == (2, 2)
            assert int(cm.sum()) == len(y_test)
            assert "FAKE" in metrics["classification_report"]
            assert "REAL" in metrics["classification_report"]

    def test_train_and_evaluate_saves_artifacts_and_reports(self, tmp_path: Path):
        csv_path = tmp_path / "synthetic_news.csv"
        _build_synthetic_corpus(n_per_class=25).to_csv(csv_path, index=False)

        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        result = train_and_evaluate(
            dataset_path=csv_path,
            models_dir=models_dir,
            reports_dir=reports_dir,
            auto_download=False,
            min_df=1,
        )

        assert result["best_model_name"] in {
            "Logistic Regression",
            "Multinomial Naive Bayes",
        }
        assert (models_dir / "best_model.joblib").exists()
        assert (models_dir / "tfidf_vectorizer.joblib").exists()
        assert (models_dir / "logistic_regression.joblib").exists()
        assert (models_dir / "multinomial_nb.joblib").exists()
        assert (models_dir / "evaluation_metrics.json").exists()
        assert (reports_dir / "model_evaluation.txt").exists()
        assert (reports_dir / "confusion_matrix.png").exists()
        assert (reports_dir / "model_comparison.png").exists()

    def test_plotting_helpers_create_figures(self, tmp_path: Path):
        cm_fig = plot_confusion_matrix(
            [[10, 1], [2, 12]],
            model_name="Logistic Regression",
            save_path=tmp_path / "cm.png",
        )
        assert cm_fig is not None
        assert (tmp_path / "cm.png").exists()

        cmp_fig = plot_model_comparison(
            {
                "Logistic Regression": {
                    "accuracy": 0.92,
                    "precision": 0.92,
                    "recall": 0.92,
                    "f1_score": 0.92,
                },
                "Multinomial Naive Bayes": {
                    "accuracy": 0.89,
                    "precision": 0.89,
                    "recall": 0.89,
                    "f1_score": 0.89,
                },
            },
            save_path=tmp_path / "cmp.png",
        )
        assert cmp_fig is not None
        assert (tmp_path / "cmp.png").exists()
