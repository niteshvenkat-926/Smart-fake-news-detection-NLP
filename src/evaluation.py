"""
Evaluation and Visualization Module for Smart Fake News Detection.

Computes classification metrics, generates confusion matrix and model
comparison plots using Matplotlib/Seaborn, and exports text reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Use non-interactive backend so plotting works cleanly in headless tests & Streamlit
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import (
    CONFUSION_MATRIX_PATH,
    MODEL_COMPARISON_CHART_PATH,
    MODEL_EVALUATION_REPORT_PATH,
)

CLASS_NAMES = ["FAKE (0)", "REAL (1)"]


def compute_metrics(
    y_true: Any,
    y_pred: Any,
) -> dict[str, Any]:
    """
    Compute classification metrics for binary fake news detection.

    Uses weighted averages for overall summary and preserves per-class
    classification report details plus the 2x2 confusion matrix.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "classification_report": report_text,
        "classification_report_dict": report_dict,
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    model_name: str = "Best Model",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a confusion matrix heatmap figure and optionally save it."""
    cm_array = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=150)
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted FAKE", "Predicted REAL"],
        yticklabels=["Actual FAKE", "Actual REAL"],
        cbar=True,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")

    return fig


def plot_model_comparison(
    metrics_by_model: dict[str, dict[str, Any]],
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a grouped bar chart comparing Accuracy, Precision, Recall, and F1."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    model_names = list(metrics_by_model.keys())

    x = np.arange(len(metric_labels))
    width = 0.35 if len(model_names) == 2 else 0.6 / max(len(model_names), 1)
    palette = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6"]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for idx, model_name in enumerate(model_names):
        values = [metrics_by_model[model_name][k] * 100 for k in metric_keys]
        offset = (idx - (len(model_names) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=model_name,
            color=palette[idx % len(palette)],
            edgecolor="white",
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")

    return fig


def save_evaluation_report(
    metrics_by_model: dict[str, dict[str, Any]],
    best_model_name: str,
    dataset_info: dict[str, Any] | None = None,
    report_path: Path | str = MODEL_EVALUATION_REPORT_PATH,
    cm_path: Path | str = CONFUSION_MATRIX_PATH,
    comparison_path: Path | str = MODEL_COMPARISON_CHART_PATH,
) -> Path:
    """
    Save text evaluation summary and chart artifacts to the reports directory.
    """
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "=" * 72,
        "SMART FAKE NEWS DETECTION — MODEL EVALUATION REPORT",
        "=" * 72,
        "",
    ]

    if dataset_info:
        lines.extend(
            [
                "DATASET SUMMARY:",
                f"  Total Articles : {dataset_info.get('total_articles', 'N/A')}",
                f"  Train Samples  : {dataset_info.get('train_samples', 'N/A')}",
                f"  Test Samples   : {dataset_info.get('test_samples', 'N/A')}",
                f"  FAKE Count     : {dataset_info.get('fake_count', 'N/A')}",
                f"  REAL Count     : {dataset_info.get('real_count', 'N/A')}",
                "",
            ]
        )

    lines.append(f"SELECTED BEST MODEL: {best_model_name}")
    lines.append("-" * 72)

    for model_name, metrics in metrics_by_model.items():
        cm = metrics["confusion_matrix"]
        lines.extend(
            [
                "",
                f"Model: {model_name}",
                f"  Accuracy  : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)",
                f"  Precision : {metrics['precision']:.4f}",
                f"  Recall    : {metrics['recall']:.4f}",
                f"  F1-Score  : {metrics['f1_score']:.4f}",
                f"  Confusion Matrix [[TN, FP], [FN, TP]]: {cm}",
                "",
                "  Classification Report:",
                *[f"    {row}" for row in metrics["classification_report"].splitlines()],
                "-" * 72,
            ]
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")

    # Generate and save charts for the selected best model and comparison
    best_cm = metrics_by_model[best_model_name]["confusion_matrix"]
    fig_cm = plot_confusion_matrix(best_cm, model_name=best_model_name, save_path=cm_path)
    plt.close(fig_cm)

    fig_cmp = plot_model_comparison(metrics_by_model, save_path=comparison_path)
    plt.close(fig_cmp)

    return out_path
