"""Unit tests for prediction, artifact loading, and input/error validation."""

from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.predict import load_artifacts, predict_news


@pytest.fixture
def trained_dummy_artifacts(tmp_path: Path):
    """Train and persist a small deterministic classifier & vectorizer in tmp_path."""
    texts = [
        "reuters central bank interest rate policy inflation report",
        "parliament senate legislation vote federal government budget",
        "shocking miracle cure secret conspiracy viral hoax",
        "aliens secret government mind control glowing water",
    ]
    labels = [1, 1, 0, 0]

    vec = TfidfVectorizer()
    X = vec.fit_transform(texts)
    clf = LogisticRegression(random_state=42)
    clf.fit(X, labels)

    model_path = tmp_path / "best_model.joblib"
    vec_path = tmp_path / "tfidf_vectorizer.joblib"
    joblib.dump(clf, model_path)
    joblib.dump(vec, vec_path)
    return model_path, vec_path


class TestPredictionModule:
    """Tests covering model loading, prediction output schema, and edge cases."""

    def test_missing_trained_model_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="Trained model file not found"):
            load_artifacts(
                model_path=tmp_path / "missing_model.joblib",
                vectorizer_path=tmp_path / "missing_vec.joblib",
            )

    def test_model_loading_succeeds(self, trained_dummy_artifacts):
        model_path, vec_path = trained_dummy_artifacts
        model, vectorizer, metadata = load_artifacts(
            model_path=model_path,
            vectorizer_path=vec_path,
            metrics_path=model_path.parent / "nonexistent.json",
        )
        assert hasattr(model, "predict")
        assert hasattr(vectorizer, "transform")
        assert isinstance(metadata, dict)

    def test_predict_normal_english_news_article(self, trained_dummy_artifacts):
        model_path, vec_path = trained_dummy_artifacts
        article = (
            "The central bank announced updated policy guidance following its monthly "
            "economic review of inflation and employment indicators."
        )
        result = predict_news(
            article, model_path=model_path, vectorizer_path=vec_path
        )
        assert result["prediction"] in {"REAL", "FAKE"}
        assert 0.0 <= result["confidence"] <= 1.0
        assert 0.0 <= result["confidence_pct"] <= 100.0
        assert set(result["probabilities"].keys()) == {"FAKE", "REAL"}
        assert len(result["cleaned_text"]) > 0
        assert "not a verified probability" in result["score_explanation"].lower()
        assert "not fact-checking verification" in result["disclaimer"].lower()

    def test_predict_real_and_fake_news_like_samples_return_valid_schema(
        self, trained_dummy_artifacts
    ):
        model_path, vec_path = trained_dummy_artifacts
        real_like = (
            "Reuters: Federal government officials passed the annual budget legislation."
        )
        fake_like = (
            "SHOCKING SECRET HOAX!! Miracle aliens water conspiracy hidden truth!!"
        )

        res_real = predict_news(
            real_like, model_path=model_path, vectorizer_path=vec_path
        )
        res_fake = predict_news(
            fake_like, model_path=model_path, vectorizer_path=vec_path
        )

        # Software correctness: valid prediction contract & probabilities sum ~ 1.0
        for res in (res_real, res_fake):
            assert res["prediction"] in {"REAL", "FAKE"}
            prob_sum = res["probabilities"]["FAKE"] + res["probabilities"]["REAL"]
            assert pytest.approx(prob_sum, abs=1e-2) == 1.0

    def test_predict_very_short_text(self, trained_dummy_artifacts):
        model_path, vec_path = trained_dummy_artifacts
        res = predict_news("Policy", model_path=model_path, vectorizer_path=vec_path)
        assert res["prediction"] in {"REAL", "FAKE"}
        assert res["cleaned_text"] == "policy"

    def test_predict_long_article(self, trained_dummy_artifacts):
        model_path, vec_path = trained_dummy_artifacts
        long_text = " ".join(
            [
                "Officials reviewed economic inflation reports and legislative budget proposals."
            ]
            * 120
        )
        res = predict_news(long_text, model_path=model_path, vectorizer_path=vec_path)
        assert res["prediction"] in {"REAL", "FAKE"}
        assert len(res["cleaned_text"]) > 100

    @pytest.mark.parametrize(
        "bad_input",
        [
            "",
            "    \n\t   ",
            "!@#$%^&*()_+=-",
            "1234567890",
            None,
            42,
            {"text": "news"},
        ],
    )
    def test_predict_invalid_inputs_raise_value_error(
        self, trained_dummy_artifacts, bad_input
    ):
        model_path, vec_path = trained_dummy_artifacts
        with pytest.raises(ValueError):
            predict_news(bad_input, model_path=model_path, vectorizer_path=vec_path)
