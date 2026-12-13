"""
Prediction Module for Smart Fake News Detection.

Loads saved Joblib model and TF-IDF vectorizer artifacts, validates user input,
runs NLP preprocessing, and produces REAL/FAKE predictions along with model
confidence scores and required fact-checking disclaimers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import BEST_MODEL_PATH, LABEL_MAP, METRICS_PATH, VECTORIZER_PATH
from src.preprocessing import TextPreprocessor, validate_input_text

MODEL_SCORE_EXPLANATION = (
    "This confidence score reflects the statistical certainty of the machine learning "
    "model based on learned TF-IDF word/phrase patterns in the training corpus. It is a "
    "model score, NOT a verified probability of factual truth."
)

FACT_CHECK_WARNING = (
    "⚠️ Disclaimer: Automated predictions analyze writing style and linguistic patterns "
    "only. They are NOT fact-checking verification and should not replace trusted "
    "journalism or independent source verification."
)


def load_artifacts(
    model_path: Path | str = BEST_MODEL_PATH,
    vectorizer_path: Path | str = VECTORIZER_PATH,
    metrics_path: Path | str = METRICS_PATH,
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Load trained classifier, TF-IDF vectorizer, and optional evaluation metadata.

    Raises:
        FileNotFoundError: If model or vectorizer file does not exist.
    """
    m_path = Path(model_path)
    v_path = Path(vectorizer_path)
    meta_path = Path(metrics_path)

    if not m_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{m_path}'. "
            "Please run the training pipeline first (python -m src.train)."
        )
    if not v_path.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer file not found at '{v_path}'. "
            "Please run the training pipeline first (python -m src.train)."
        )

    model = joblib.load(m_path)
    vectorizer = joblib.load(v_path)

    metadata: dict[str, Any] = {}
    if meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}

    return model, vectorizer, metadata


def _extract_probabilities(model: Any, X_vec: Any, predicted_label: int) -> dict[str, float]:
    """Extract normalized class probabilities for FAKE (0) and REAL (1)."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        prob_map = {LABEL_MAP.get(int(cls), str(cls)): float(p) for cls, p in zip(classes, probs)}
        return {
            "FAKE": round(prob_map.get("FAKE", 0.0), 4),
            "REAL": round(prob_map.get("REAL", 0.0), 4),
        }

    if hasattr(model, "decision_function"):
        score = float(model.decision_function(X_vec)[0])
        prob_real = float(1.0 / (1.0 + np.exp(-score)))
        return {
            "FAKE": round(1.0 - prob_real, 4),
            "REAL": round(prob_real, 4),
        }

    # Deterministic fallback when classifier exposes neither predict_proba nor decision_function
    return {
        "FAKE": 1.0 if predicted_label == 0 else 0.0,
        "REAL": 1.0 if predicted_label == 1 else 0.0,
    }


def predict_news(
    text: Any,
    model: Any | None = None,
    vectorizer: Any | None = None,
    model_path: Path | str = BEST_MODEL_PATH,
    vectorizer_path: Path | str = VECTORIZER_PATH,
    metrics_path: Path | str = METRICS_PATH,
    metadata: dict[str, Any] | None = None,
    preprocessor: TextPreprocessor | None = None,
) -> dict[str, Any]:
    """
    Validate, preprocess, vectorize, and classify a news headline or article.

    Args:
        text: Raw headline or article text.
        model: Optional pre-loaded classifier instance.
        vectorizer: Optional pre-loaded TfidfVectorizer instance.
        model_path: Path to saved model if `model` is not supplied.
        vectorizer_path: Path to saved vectorizer if `vectorizer` is not supplied.
        metrics_path: Optional path to evaluation_metrics.json.
        metadata: Optional pre-loaded evaluation metadata dictionary.
        preprocessor: Optional TextPreprocessor instance.

    Returns:
        Dictionary containing prediction ('REAL' or 'FAKE'), confidence score,
        class probabilities, cleaned text, preprocessing breakdown, and disclaimers.

    Raises:
        ValueError: If input text is invalid, empty, or lacks meaningful tokens.
        FileNotFoundError: If model or vectorizer artifacts cannot be found.
    """
    # Validate input text first
    cleaned_text = validate_input_text(text)

    prep = preprocessor or TextPreprocessor()
    prep_details = prep.preprocess_with_details(text)

    resolved_metadata: dict[str, Any] = metadata or {}
    if model is None or vectorizer is None:
        loaded_model, loaded_vectorizer, loaded_metadata = load_artifacts(
            model_path=model_path,
            vectorizer_path=vectorizer_path,
            metrics_path=metrics_path,
        )
        model = model or loaded_model
        vectorizer = vectorizer or loaded_vectorizer
        if not resolved_metadata:
            resolved_metadata = loaded_metadata

    X_vec = vectorizer.transform([cleaned_text])
    raw_pred = int(model.predict(X_vec)[0])
    prediction_label = LABEL_MAP.get(raw_pred, "FAKE" if raw_pred == 0 else "REAL")

    probabilities = _extract_probabilities(model, X_vec, raw_pred)
    confidence = float(probabilities[prediction_label])

    model_name = resolved_metadata.get("best_model_name") or type(model).__name__

    return {
        "prediction": prediction_label,
        "label_id": raw_pred,
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 2),
        "probabilities": probabilities,
        "cleaned_text": cleaned_text,
        "preprocessing_details": prep_details,
        "model_name": model_name,
        "score_explanation": MODEL_SCORE_EXPLANATION,
        "disclaimer": FACT_CHECK_WARNING,
    }
