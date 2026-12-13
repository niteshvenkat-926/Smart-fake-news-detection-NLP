"""Unit tests for LIME local explainability module."""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.explainability import explain_instance_lime, plot_lime_explanation


@pytest.fixture
def fitted_models_and_vectorizer():
    texts = [
        "reuters central bank interest rate economic policy report",
        "washington senate federal government budget legislation",
        "shocking miracle cure conspiracy secret hoax viral",
        "breaking secret alien glowing water hidden truth",
    ]
    labels = [1, 1, 0, 0]
    vec = TfidfVectorizer()
    X = vec.fit_transform(texts)
    lr = LogisticRegression(random_state=42).fit(X, labels)
    nb = MultinomialNB().fit(X, labels)
    return lr, nb, vec


class TestExplainabilityLIME:
    """Tests for LIME text explanations and visualization."""

    def test_lime_explains_both_lr_and_nb(self, fitted_models_and_vectorizer):
        lr, nb, vec = fitted_models_and_vectorizer
        sample = "Reuters reports federal economic policy and interest rate update."

        for clf in (lr, nb):
            exp = explain_instance_lime(
                text=sample,
                model=clf,
                vectorizer=vec,
                num_features=5,
                num_samples=120,
            )
            assert exp["prediction"] in {"FAKE", "REAL"}
            assert set(exp["probabilities"].keys()) == {"FAKE", "REAL"}
            assert len(exp["feature_weights"]) > 0
            for tok, weight in exp["feature_weights"]:
                assert isinstance(tok, str)
                assert isinstance(weight, float)

    def test_lime_empty_input_raises_value_error(self, fitted_models_and_vectorizer):
        lr, _, vec = fitted_models_and_vectorizer
        with pytest.raises(ValueError):
            explain_instance_lime("", model=lr, vectorizer=vec)

    def test_lime_plot_saves_png(self, fitted_models_and_vectorizer, tmp_path: Path):
        lr, _, vec = fitted_models_and_vectorizer
        exp = explain_instance_lime(
            "Shocking secret hoax viral miracle cure!",
            model=lr,
            vectorizer=vec,
            num_features=4,
            num_samples=100,
        )
        out = tmp_path / "lime_plot.png"
        fig = plot_lime_explanation(exp, save_path=out)
        plt.close(fig)
        assert out.exists()
