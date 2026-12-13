"""End-to-end integration tests for dataset -> training -> saving -> loading -> prediction."""

from pathlib import Path

import pandas as pd

from config import BEST_MODEL_PATH, VECTORIZER_PATH
from src.data_loader import load_dataset
from src.predict import load_artifacts, predict_news
from src.train import train_and_evaluate


class TestEndToEndIntegration:
    """Integration tests covering full ML lifecycle and saved production artifacts."""

    def test_full_pipeline_from_csv_to_saved_prediction(self, tmp_path: Path):
        # 1. Create dataset CSV
        csv_path = tmp_path / "integration_news.csv"
        rows = []
        for i in range(20):
            rows.append(
                {
                    "title": f"Senate approves infrastructure bill {i}",
                    "text": f"Lawmakers voted in Washington on federal budget policy {i}.",
                    "label": "REAL",
                }
            )
            rows.append(
                {
                    "title": f"Shocking secret moon crystal miracle {i}",
                    "text": f"Viral blog claims hidden cure conspiracy hoax {i}.",
                    "label": "FAKE",
                }
            )
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        # 2. Load dataset
        df = load_dataset(dataset_path=csv_path)
        assert len(df) == 40

        # 3. Train & save models
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        train_result = train_and_evaluate(
            dataset_path=csv_path,
            models_dir=models_dir,
            reports_dir=reports_dir,
            auto_download=False,
            min_df=1,
        )
        assert "best_model_name" in train_result

        # 4. Load saved artifacts & predict
        model_path = models_dir / "best_model.joblib"
        vec_path = models_dir / "tfidf_vectorizer.joblib"
        metrics_path = models_dir / "evaluation_metrics.json"

        model, vec, meta = load_artifacts(model_path, vec_path, metrics_path)
        assert meta["best_model_name"] == train_result["best_model_name"]

        pred_result = predict_news(
            "Washington lawmakers voted on the federal infrastructure budget.",
            model=model,
            vectorizer=vec,
            metadata=meta,
        )
        assert pred_result["prediction"] in {"REAL", "FAKE"}
        assert 0.0 <= pred_result["confidence"] <= 1.0

    def test_saved_project_model_loads_and_predicts_if_present(self):
        """Verify the trained project artifacts in models/ load and predict cleanly."""
        if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            import pytest

            pytest.skip("Production model not yet trained in models/.")

        result = predict_news(
            "WASHINGTON (Reuters) - Lawmakers debated the annual economic budget report."
        )
        assert result["prediction"] in {"REAL", "FAKE"}
        assert 0.0 <= result["confidence"] <= 1.0
        assert len(result["cleaned_text"]) > 0
