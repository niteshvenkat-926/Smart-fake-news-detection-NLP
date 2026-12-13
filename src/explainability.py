"""
Explainability Module (LIME) for Smart Fake News Detection.

Uses Local Interpretable Model-agnostic Explanations (LIME) via
`lime.lime_text.LimeTextExplainer` to surface token-level contributions
pushing individual predictions toward FAKE (0) or REAL (1) for both
Logistic Regression and Multinomial Naive Bayes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lime.lime_text import LimeTextExplainer

from config import LABEL_MAP, RANDOM_SEED
from src.preprocessing import TextPreprocessor


def explain_instance_lime(
    text: str,
    model: Any,
    vectorizer: Any,
    preprocessor: TextPreprocessor | None = None,
    num_features: int = 10,
    num_samples: int = 400,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Generate a LIME local explanation for a single raw news text.

    Feature weights are computed relative to label 1 (REAL):
      - Positive weight (> 0): token pushes prediction toward REAL
      - Negative weight (< 0): token pushes prediction toward FAKE
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text for LIME explanation must be a non-empty string.")

    prep = preprocessor or TextPreprocessor()

    def _predict_proba_raw(raw_texts: list[str]) -> np.ndarray:
        cleaned = [prep.preprocess(t) if isinstance(t, str) else "" for t in raw_texts]
        X_vec = vectorizer.transform(cleaned)
        return model.predict_proba(X_vec)

    explainer = LimeTextExplainer(
        class_names=["FAKE", "REAL"],
        random_state=random_state,
    )
    exp = explainer.explain_instance(
        text_instance=text,
        classifier_fn=_predict_proba_raw,
        labels=(1,),
        num_features=num_features,
        num_samples=num_samples,
    )

    probs = _predict_proba_raw([text])[0]
    pred_idx = int(np.argmax(probs))
    weights = [(str(tok), round(float(w), 4)) for tok, w in exp.as_list(label=1)]

    return {
        "prediction": LABEL_MAP[pred_idx],
        "probabilities": {
            "FAKE": round(float(probs[0]), 4),
            "REAL": round(float(probs[1]), 4),
        },
        "feature_weights": weights,
        "local_pred_score": round(float(exp.local_pred[0]), 4)
        if getattr(exp, "local_pred", None) is not None
        else None,
        "intercept": round(float(exp.intercept[1]), 4)
        if 1 in getattr(exp, "intercept", {})
        else None,
    }


def plot_lime_explanation(
    explanation: dict[str, Any],
    title: str = "LIME Token Contributions",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a horizontal bar chart of LIME token weights (FAKE vs REAL)."""
    weights = explanation["feature_weights"]
    # Reverse order so highest-magnitude token appears at top
    ordered = list(reversed(weights))
    tokens = [t for t, _ in ordered]
    vals = [w for _, w in ordered]
    colors = ["#10B981" if v >= 0 else "#EF4444" for v in vals]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    y_pos = np.arange(len(tokens))
    ax.barh(y_pos, vals, color=colors, edgecolor="white")
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tokens, fontsize=9.5)
    ax.set_xlabel("LIME Weight (< 0 pushes FAKE | > 0 pushes REAL)", fontsize=9.5)
    ax.set_title(
        f"{title}\nPred: {explanation['prediction']} "
        f"(FAKE={explanation['probabilities']['FAKE']:.2%}, "
        f"REAL={explanation['probabilities']['REAL']:.2%})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_lime_panel(
    sample_explanations: list[dict[str, Any]],
    save_path: Path | str,
) -> plt.Figure:
    """
    Create a multi-panel figure comparing LIME explanations across
    representative samples (e.g., TP, TN, FP, FN) and models.
    """
    n = len(sample_explanations)
    cols = 2
    rows = max((n + 1) // 2, 1)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.2 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, item in enumerate(sample_explanations):
        ax = axes_flat[idx]
        exp = item["explanation"]
        ordered = list(reversed(exp["feature_weights"]))
        tokens = [t for t, _ in ordered]
        vals = [w for _, w in ordered]
        colors = ["#10B981" if v >= 0 else "#EF4444" for v in vals]

        y_pos = np.arange(len(tokens))
        ax.barh(y_pos, vals, color=colors, edgecolor="white")
        ax.axvline(0.0, color="#334155", linewidth=0.9, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(tokens, fontsize=8.5)
        ax.set_xlabel("LIME Weight (< 0 FAKE | > 0 REAL)", fontsize=8.5)
        ax.set_title(
            f"{item['case_label']} — {item['model_name']}\n"
            f"Actual: {item['actual_label']} | Pred: {exp['prediction']} "
            f"({exp['probabilities'][exp['prediction']]:.1%})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.4)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "LIME Local Explanations Across Representative Predictions",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    return fig
