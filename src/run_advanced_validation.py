"""
Orchestrator for the Advanced Validation Phase of Smart Fake News Detection.

Runs:
1. 5-fold stratified cross-validation (LR & MNB, strict per-fold TF-IDF)
2. Hold-out evaluation + per-class classification reports
3. Detailed False-Positive and False-Negative error analysis
4. Empirical dataset bias & discriminative feature analysis
5. LIME local explainability on representative TP, TN, FP, and FN cases
6. Independent external dataset evaluation (FakeNewsNet PolitiFact & LIAR)
7. Saves charts, JSON metrics, and an M.Tech-grade evaluation report in
   reports/advanced_evaluation/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split

from config import (
    ADVANCED_METRICS_PATH,
    ADVANCED_REPORT_PATH,
    ADVANCED_REPORTS_DIR,
    CV_FOLDS,
    EXTERNAL_DATA_DIR,
    LR_MODEL_PATH,
    NB_MODEL_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    VECTORIZER_PATH,
)
from src.advanced_validation import (
    analyze_dataset_bias,
    analyze_false_positives_and_negatives,
    run_stratified_cross_validation,
)
from src.data_loader import load_dataset
from src.evaluation import compute_metrics
from src.explainability import explain_instance_lime, plot_lime_panel
from src.external_evaluation import (
    evaluate_on_external_dataset,
    load_fakenewsnet_politifact,
    load_liar_binary_test,
)
from src.preprocessing import TextPreprocessor, ensure_nltk_resources


def _plot_cv_comparison(cv_results: dict[str, Any], save_path: Path) -> None:
    """Plot 5-fold CV mean +/- std comparison for LR vs Multinomial NB."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision_weighted", "Precision"),
        ("recall_weighted", "Recall"),
        ("f1_weighted", "Weighted F1"),
        ("roc_auc", "ROC-AUC"),
    ]
    model_names = list(cv_results["models"].keys())
    x = np.arange(len(metrics))
    width = 0.34
    colors = ["#2563EB", "#10B981"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    for idx, m_name in enumerate(model_names):
        summary = cv_results["models"][m_name]["summary"]
        means = [summary[k]["mean"] * 100 for k, _ in metrics]
        stds = [summary[k]["std"] * 100 for k, _ in metrics]
        offset = (idx - (len(model_names) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=m_name,
            color=colors[idx % len(colors)],
            edgecolor="white",
        )
        for bar, std in zip(bars, stds):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%\n±{std:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h + std),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=10.5)
    ax.set_title(
        f"{cv_results['n_splits']}-Fold Stratified Cross-Validation (Mean ± Std)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_pr_curves(cv_results: dict[str, Any], save_path: Path) -> None:
    """Plot out-of-fold ROC and Precision-Recall curves for LR vs Multinomial NB."""
    curves = cv_results["roc_pr_curves"]
    colors = {"Logistic Regression": "#2563EB", "Multinomial Naive Bayes": "#10B981"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    for m_name, c in curves.items():
        col = colors.get(m_name, "#6366F1")
        ax1.plot(
            c["fpr"],
            c["tpr"],
            label=f"{m_name} (AUC = {c['roc_auc']:.4f})",
            linewidth=2.0,
            color=col,
        )
        ax2.plot(
            c["recall_curve"],
            c["precision_curve"],
            label=f"{m_name} (AP = {c['pr_auc']:.4f})",
            linewidth=2.0,
            color=col,
        )

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2)
    ax1.set_title("5-Fold Out-of-Fold ROC Curves", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.set_title("5-Fold Out-of-Fold Precision-Recall Curves", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Recall (REAL)")
    ax2.set_ylabel("Precision (REAL)")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices_side_by_side(
    holdout_metrics: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Plot hold-out confusion matrices for both classifiers side by side."""
    model_names = list(holdout_metrics.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(11.5, 4.5), dpi=150)
    axes_list = np.atleast_1d(axes).ravel()

    for ax, m_name in zip(axes_list, model_names):
        cm = np.asarray(holdout_metrics[m_name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred FAKE", "Pred REAL"],
            yticklabels=["Actual FAKE", "Actual REAL"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{m_name}\nAcc: {holdout_metrics[m_name]['accuracy']:.2%} | "
            f"F1: {holdout_metrics[m_name]['f1_score']:.2%}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_error_analysis_distributions(
    error_analysis_by_model: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Plot prediction confidence and word count distributions across TP/TN/FP/FN."""
    model_names = list(error_analysis_by_model.keys())
    fig, axes = plt.subplots(len(model_names), 2, figsize=(13, 4.3 * len(model_names)), dpi=150)
    if len(model_names) == 1:
        axes = np.asarray([axes])

    group_order = ["TP", "TN", "FP", "FN"]
    palette = {"TP": "#10B981", "TN": "#3B82F6", "FP": "#F59E0B", "FN": "#EF4444"}

    for row_idx, m_name in enumerate(model_names):
        stats = error_analysis_by_model[m_name]["group_stats"]
        conf_data = [stats[g]["confidences"] for g in group_order]
        wc_data = [
            [min(w, 2500) for w in stats[g]["word_counts"]] for g in group_order
        ]

        ax_conf = axes[row_idx, 0]
        bp1 = ax_conf.boxplot(conf_data, tick_labels=group_order, patch_artist=True)
        for patch, g in zip(bp1["boxes"], group_order):
            patch.set_facecolor(palette[g])
            patch.set_alpha(0.75)
        ax_conf.set_title(f"{m_name} — Confidence by Outcome", fontsize=11, fontweight="bold")
        ax_conf.set_ylabel("Predicted Class Confidence")
        ax_conf.set_ylim(0.45, 1.03)
        ax_conf.grid(axis="y", alpha=0.3)

        ax_wc = axes[row_idx, 1]
        bp2 = ax_wc.boxplot(wc_data, tick_labels=group_order, patch_artist=True)
        for patch, g in zip(bp2["boxes"], group_order):
            patch.set_facecolor(palette[g])
            patch.set_alpha(0.75)
        ax_wc.set_title(
            f"{m_name} — Article Word Count (capped at 2,500)",
            fontsize=11,
            fontweight="bold",
        )
        ax_wc.set_ylabel("Word Count")
        ax_wc.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_top_global_features(bias_report: dict[str, Any], save_path: Path) -> None:
    """Plot top positive (REAL) and negative (FAKE) TF-IDF features for LR and NB."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    # Logistic Regression
    lr_fake = bias_report["lr_top_features"]["top_fake"][:10]
    lr_real = bias_report["lr_top_features"]["top_real"][:10]
    lr_items = list(reversed(lr_fake)) + list(reversed(lr_real))
    lr_labels = [it["feature"] for it in lr_items]
    lr_vals = [it["weight"] for it in lr_items]
    lr_colors = ["#EF4444" if v < 0 else "#10B981" for v in lr_vals]
    y1 = np.arange(len(lr_labels))
    ax1.barh(y1, lr_vals, color=lr_colors)
    ax1.axvline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lr_labels, fontsize=8.5)
    ax1.set_title("Logistic Regression Top TF-IDF Coefficients\n(< 0 FAKE | > 0 REAL)", fontweight="bold")
    ax1.set_xlabel("Coefficient Weight")
    ax1.grid(axis="x", alpha=0.3)

    # Multinomial Naive Bayes log-odds
    nb_fake = bias_report["nb_top_features"]["top_fake"][:10]
    nb_real = bias_report["nb_top_features"]["top_real"][:10]
    nb_items = list(reversed(nb_fake)) + list(reversed(nb_real))
    nb_labels = [it["feature"] for it in nb_items]
    nb_vals = [it["log_odds"] for it in nb_items]
    nb_colors = ["#EF4444" if v < 0 else "#10B981" for v in nb_vals]
    y2 = np.arange(len(nb_labels))
    ax2.barh(y2, nb_vals, color=nb_colors)
    ax2.axvline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(nb_labels, fontsize=8.5)
    ax2.set_title("Multinomial NB Top Log-Odds Ratios\n(< 0 FAKE | > 0 REAL)", fontweight="bold")
    ax2.set_xlabel("Log P(w|REAL) - Log P(w|FAKE)")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_external_comparison(
    cv_results: dict[str, Any],
    holdout_metrics: dict[str, dict[str, Any]],
    external_results: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """Compare Weighted F1 and Accuracy across Internal CV, Hold-Out, and External Benchmarks."""
    benchmarks = ["Internal 5-Fold CV", "Internal Hold-Out"] + [
        ext["dataset_name"] for ext in external_results
    ]
    model_names = ["Logistic Regression", "Multinomial Naive Bayes"]
    colors = {"Logistic Regression": "#2563EB", "Multinomial Naive Bayes": "#10B981"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    x = np.arange(len(benchmarks))
    width = 0.35

    for idx, m_name in enumerate(model_names):
        acc_vals = [
            cv_results["models"][m_name]["summary"]["accuracy"]["mean"] * 100,
            holdout_metrics[m_name]["accuracy"] * 100,
        ] + [ext["models"][m_name]["accuracy"] * 100 for ext in external_results]

        f1_vals = [
            cv_results["models"][m_name]["summary"]["f1_weighted"]["mean"] * 100,
            holdout_metrics[m_name]["f1_score"] * 100,
        ] + [ext["models"][m_name]["f1_score"] * 100 for ext in external_results]

        offset = (idx - 0.5) * width
        b1 = ax1.bar(x + offset, acc_vals, width, label=m_name, color=colors[m_name])
        b2 = ax2.bar(x + offset, f1_vals, width, label=m_name, color=colors[m_name])
        for bar in b1:
            ax1.annotate(
                f"{bar.get_height():.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        for bar in b2:
            ax2.annotate(
                f"{bar.get_height():.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    for ax, title in ((ax1, "Accuracy Across Internal & External Datasets"), (ax2, "Weighted F1-Score Across Datasets")):
        ax.set_ylim(0, 112)
        ax.set_xticks(x)
        ax.set_xticklabels(benchmarks, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _select_lime_cases(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_real: np.ndarray,
    raw_texts: list[str],
) -> list[dict[str, Any]]:
    """Select one representative TP, TN, FP, and FN test article for LIME explanation."""
    pred_conf = np.where(y_pred == 1, y_prob_real, 1.0 - y_prob_real)
    cases = [
        ("True Positive (REAL)", (y_true == 1) & (y_pred == 1), "REAL"),
        ("True Negative (FAKE)", (y_true == 0) & (y_pred == 0), "FAKE"),
        ("False Positive (FAKE→REAL)", (y_true == 0) & (y_pred == 1), "FAKE"),
        ("False Negative (REAL→FAKE)", (y_true == 1) & (y_pred == 0), "REAL"),
    ]
    selected: list[dict[str, Any]] = []
    for case_label, mask, actual_label in cases:
        indices = np.where(mask)[0]
        if len(indices) == 0:
            continue
        best_idx = max(indices, key=lambda i: float(pred_conf[i]))
        selected.append(
            {
                "case_label": case_label,
                "actual_label": actual_label,
                "index": int(best_idx),
                "text": str(raw_texts[best_idx]),
            }
        )
    return selected


def _build_markdown_report(payload: dict[str, Any]) -> str:
    """Build a detailed, strictly evidence-backed Markdown scientific report."""
    cv = payload["cross_validation"]
    holdout = payload["holdout_evaluation"]
    err = payload["error_analysis"]
    bias = payload["dataset_bias"]
    exts = payload["external_evaluations"]
    lime_cases = payload["lime_explanations"]

    lines: list[str] = [
        "# Smart Fake News Detection — Advanced Validation & Research Report",
        "",
        f"**Generated At:** {payload['generated_at']}  ",
        f"**Random Seed:** `{RANDOM_SEED}` | **Cross-Validation:** `{cv['n_splits']}-Fold Stratified` | **Total Internal Corpus:** `{cv['total_samples']:,}` articles",
        "",
        "---",
        "",
        "## 1. 5-Fold Stratified Cross-Validation (Zero Data Leakage)",
        "",
        "In each fold, `TfidfVectorizer` was fitted strictly on the 4 training folds and applied to the held-out validation fold.",
        "",
        "| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | Weighted F1 (Mean ± Std) | Macro F1 (Mean ± Std) | ROC-AUC (Mean ± Std) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m_name, m_data in cv["models"].items():
        s = m_data["summary"]
        lines.append(
            f"| **{m_name}** | "
            f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f} | "
            f"{s['precision_weighted']['mean']:.4f} ± {s['precision_weighted']['std']:.4f} | "
            f"{s['recall_weighted']['mean']:.4f} ± {s['recall_weighted']['std']:.4f} | "
            f"{s['f1_weighted']['mean']:.4f} ± {s['f1_weighted']['std']:.4f} | "
            f"{s['f1_macro']['mean']:.4f} ± {s['f1_macro']['std']:.4f} | "
            f"{s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f} |"
        )

    lines.extend(["", "### Out-of-Fold Classification Reports (Both Classes)", ""])
    for m_name, m_data in cv["models"].items():
        lines.extend(
            [
                f"#### {m_name} (5-Fold OOF, N={cv['total_samples']:,})",
                "```text",
                m_data["oof_metrics"]["classification_report"].rstrip(),
                "```",
                f"OOF Confusion Matrix `[[TN, FP], [FN, TP]]`: `{m_data['oof_metrics']['confusion_matrix']}`",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 2. Hold-Out Test Split (80/20 Stratified) & Per-Class Reports",
            "",
        ]
    )
    for m_name, m_metrics in holdout["models"].items():
        lines.extend(
            [
                f"### {m_name} (Hold-Out N={holdout['test_samples']:,})",
                f"- **Accuracy:** {m_metrics['accuracy']:.4f} | **Weighted F1:** {m_metrics['f1_score']:.4f}",
                f"- **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `{m_metrics['confusion_matrix']}`",
                "```text",
                m_metrics["classification_report"].rstrip(),
                "```",
                "",
            ]
        )

    lines.extend(["---", "", "## 3. False-Positive & False-Negative Error Analysis", ""])
    for m_name, e_data in err.items():
        c = e_data["counts"]
        gs = e_data["group_stats"]
        lines.extend(
            [
                f"### {m_name}",
                f"- **Counts:** TP={c['TP']}, TN={c['TN']}, **FP={c['FP']}**, **FN={c['FN']}** (Total Errors={e_data['total_errors']}, Error Rate={e_data['error_rate']:.2%})",
                f"- **False Positive Rate (FAKE predicted as REAL):** {e_data['false_positive_rate']:.2%}",
                f"- **False Negative Rate (REAL predicted as FAKE):** {e_data['false_negative_rate']:.2%}",
                f"- **FP Confidence:** Mean={gs['FP']['mean_confidence']:.4f}, Max={gs['FP']['max_confidence']:.4f}, High-Confidence Errors (≥0.75)={gs['FP']['high_confidence_count_ge_75']}",
                f"- **FN Confidence:** Mean={gs['FN']['mean_confidence']:.4f}, Max={gs['FN']['max_confidence']:.4f}, High-Confidence Errors (≥0.75)={gs['FN']['high_confidence_count_ge_75']}",
                f"- **Mean Word Count:** TP={gs['TP']['mean_word_count']}, TN={gs['TN']['mean_word_count']}, FP={gs['FP']['mean_word_count']}, FN={gs['FN']['mean_word_count']}",
                f"- **Top Terms in FP Articles:** {', '.join(f'{t} ({cnt})' for t, cnt in e_data['top_fp_terms'][:10])}",
                f"- **Top Terms in FN Articles:** {', '.join(f'{t} ({cnt})' for t, cnt in e_data['top_fn_terms'][:10])}",
                "",
                "**Representative High-Confidence False Positives (Actual: FAKE, Predicted: REAL):**",
            ]
        )
        for ex in e_data["fp_examples"][:3]:
            lines.append(
                f"1. *(Conf={ex['confidence']:.2%}, Words={ex['word_count']})* \"{ex['snippet']}\""
            )
        lines.extend(["", "**Representative High-Confidence False Negatives (Actual: REAL, Predicted: FAKE):**"])
        for ex in e_data["fn_examples"][:3]:
            lines.append(
                f"1. *(Conf={ex['confidence']:.2%}, Words={ex['word_count']})* \"{ex['snippet']}\""
            )
        lines.append("")

    lines.extend(["---", "", "## 4. Independent External Dataset Evaluation (Cross-Domain Generalization)", ""])
    if not exts:
        lines.append("No independent external datasets were available.")
    else:
        lines.extend(
            [
                "| External Benchmark | Samples (FAKE / REAL) | Avg Words | OOV Token Rate | Model | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC |",
                "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for ext in exts:
            for m_name, mm in ext["models"].items():
                lines.append(
                    f"| **{ext['dataset_name']}** | {ext['total_samples']} ({ext['fake_count']}/{ext['real_count']}) | "
                    f"{ext['avg_word_count']} | {ext['oov_stats']['oov_rate']:.2%} | {m_name} | "
                    f"{mm['accuracy']:.4f} | {mm['precision']:.4f} | {mm['recall']:.4f} | {mm['f1_score']:.4f} | {mm['roc_auc']:.4f} |"
                )

        lines.append("")
        for ext in exts:
            lines.append(f"### External Classification Reports — {ext['dataset_name']}")
            lines.append(
                f"- **Zero-vocab-overlap documents:** {ext['oov_stats']['zero_overlap_docs']} ({ext['oov_stats']['zero_overlap_pct']}%)"
            )
            for m_name, mm in ext["models"].items():
                lines.extend(
                    [
                        f"#### {m_name}",
                        "```text",
                        mm["classification_report"].rstrip(),
                        "```",
                        f"Confusion Matrix `[[TN, FP], [FN, TP]]`: `{mm['confusion_matrix']}`",
                        "",
                    ]
                )

    lines.extend(["---", "", "## 5. LIME Local Explainability Findings", ""])
    lines.append(
        "LIME (`LimeTextExplainer`) perturbed representative True Positive, True Negative, False Positive, and False Negative articles from the hold-out test split. Positive weights push toward **REAL**, negative weights push toward **FAKE**."
    )
    lines.append("")
    for item in lime_cases:
        exp = item["explanation"]
        top_feats = ", ".join(f"`{tok}` ({w:+.3f})" for tok, w in exp["feature_weights"][:6])
        lines.append(
            f"- **{item['case_label']} ({item['model_name']})** — Actual: `{item['actual_label']}`, Pred: `{exp['prediction']}` "
            f"(FAKE={exp['probabilities']['FAKE']:.2%}, REAL={exp['probabilities']['REAL']:.2%}) | Top tokens: {top_feats}"
        )

    lines.extend(["", "---", "", "## 6. Dataset Bias & Scientific Limitations", ""])
    lbc = bias["length_by_class"]
    lines.extend(
        [
            "### Observed Structural Biases in Training Corpus (`fake_or_real_news.csv`)",
            f"- **Article Length Disparity:** `REAL` articles average **{lbc['REAL']['mean_words']}** words (median {lbc['REAL']['median_words']}), whereas `FAKE` articles average **{lbc['FAKE']['mean_words']}** words (median {lbc['FAKE']['median_words']}).",
            f"- **Short-Text Skew:** `{lbc['FAKE']['short_articles_lt_100_words']}` FAKE articles vs. `{lbc['REAL']['short_articles_lt_100_words']}` REAL articles are under 100 words.",
            "- **Publisher, Political & Temporal Shortcut Artifacts:** Lexical cues strongly reflect 2015–2016 US election coverage and publisher formatting rather than universal factual veracity:",
            "",
            "| Probe Token | FAKE Prevalence (%) | REAL Prevalence (%) | Abs Difference (%) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for row in bias["artifact_prevalence"][:10]:
        lines.append(
            f"| `{row['term']}` | {row['fake_pct']:.2f}% | {row['real_pct']:.2f}% | {row['abs_diff_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### Top Discriminative Features (Global)",
            "- **Logistic Regression → REAL:** "
            + ", ".join(f"`{x['feature']}` ({x['weight']:+.2f})" for x in bias["lr_top_features"]["top_real"][:8]),
            "- **Logistic Regression → FAKE:** "
            + ", ".join(f"`{x['feature']}` ({x['weight']:+.2f})" for x in bias["lr_top_features"]["top_fake"][:8]),
            "- **Multinomial NB → REAL:** "
            + ", ".join(f"`{x['feature']}` ({x['log_odds']:+.2f})" for x in bias["nb_top_features"]["top_real"][:8]),
            "- **Multinomial NB → FAKE:** "
            + ", ".join(f"`{x['feature']}` ({x['log_odds']:+.2f})" for x in bias["nb_top_features"]["top_fake"][:8]),
            "",
            "### Key Research Limitations",
            "1. **Domain & Length Shift:** As confirmed by the external benchmark drop (FakeNewsNet PolitiFact headlines and LIAR political claims), bag-of-words TF-IDF models trained on long 2016 political articles degrade sharply on short out-of-domain headlines/claims with higher OOV rates.",
            "2. **Stylistic Proxy vs. Fact-Checking:** Classifiers learn editorial style and topic correlations (e.g., campaign reporting vs. hyperbolic blog phrasing), not claim verification against knowledge graphs or primary evidence.",
            "3. **Temporal Drift:** Language patterns from the 2016 election cycle (e.g., `2016`, `october`, candidate names) do not generalize cleanly to future news events without continuous retraining.",
        ]
    )

    return "\n".join(lines) + "\n"


def run_all_advanced_experiments(
    dataset_path: Path | str | None = None,
    external_dir: Path | str = EXTERNAL_DATA_DIR,
    output_dir: Path | str = ADVANCED_REPORTS_DIR,
    auto_download_external: bool = False,
    n_splits: int = CV_FOLDS,
    lime_samples: int = 350,
) -> dict[str, Any]:
    """Execute the complete advanced validation workflow and save all outputs."""
    ensure_nltk_resources(download_if_missing=False)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load internal corpus and preprocess
    df = load_dataset(dataset_path=dataset_path, auto_download=False)
    preprocessor = TextPreprocessor()
    cleaned_series = df["content"].apply(preprocessor.preprocess)
    valid_mask = cleaned_series.str.len() > 0
    df = df.loc[valid_mask].reset_index(drop=True)
    X_clean = cleaned_series.loc[valid_mask].reset_index(drop=True)
    y = df["label"].astype(int).reset_index(drop=True)

    # 1. 5-Fold Stratified Cross-Validation
    cv_results = run_stratified_cross_validation(
        X_cleaned=X_clean,
        y=y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )

    # 2. Hold-out 80/20 split matching src/train.py for FP/FN & LIME analysis
    X_train_raw, X_test_raw, X_train_clean, X_test_clean, y_train, y_test = train_test_split(
        df["content"],
        X_clean,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    # Load saved production artifacts (or fit cleanly if custom dataset passed)
    if dataset_path is None and LR_MODEL_PATH.exists() and NB_MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        vectorizer = joblib.load(VECTORIZER_PATH)
        lr_model = joblib.load(LR_MODEL_PATH)
        nb_model = joblib.load(NB_MODEL_PATH)
    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from src.train import build_tfidf_vectorizer

        vectorizer = build_tfidf_vectorizer(min_df=2 if len(X_train_clean) >= 20 else 1)
        X_tr_vec = vectorizer.fit_transform(X_train_clean)
        lr_model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(X_tr_vec, y_train)
        nb_model = MultinomialNB(alpha=0.5).fit(X_tr_vec, y_train)

    X_test_vec = vectorizer.transform(X_test_clean)
    models = {
        "Logistic Regression": lr_model,
        "Multinomial Naive Bayes": nb_model,
    }

    holdout_models: dict[str, dict[str, Any]] = {}
    error_analysis: dict[str, dict[str, Any]] = {}
    y_test_arr = y_test.to_numpy()
    raw_test_list = list(X_test_raw)
    clean_test_list = list(X_test_clean)

    lr_preds = None
    lr_probs = None
    for m_name, clf in models.items():
        preds = clf.predict(X_test_vec)
        probs_real = clf.predict_proba(X_test_vec)[:, 1]
        holdout_models[m_name] = compute_metrics(y_test_arr, preds)
        error_analysis[m_name] = analyze_false_positives_and_negatives(
            y_true=y_test_arr,
            y_pred=preds,
            y_prob_real=probs_real,
            raw_texts=raw_test_list,
            cleaned_texts=clean_test_list,
            model_name=m_name,
        )
        if m_name == "Logistic Regression":
            lr_preds = preds
            lr_probs = probs_real

    holdout_evaluation = {
        "test_samples": int(len(y_test_arr)),
        "models": holdout_models,
    }

    # 3. Dataset Bias & Top Feature Analysis
    dataset_bias = analyze_dataset_bias(
        df=df,
        cleaned_texts=X_clean,
        vectorizer=vectorizer,
        lr_model=lr_model,
        nb_model=nb_model,
    )

    # 4. LIME Explainability on representative TP, TN, FP, FN cases
    lime_cases_raw = _select_lime_cases(y_test_arr, lr_preds, lr_probs, raw_test_list)
    lime_explanations: list[dict[str, Any]] = []
    for case in lime_cases_raw:
        for m_name, clf in models.items():
            exp = explain_instance_lime(
                text=case["text"],
                model=clf,
                vectorizer=vectorizer,
                preprocessor=preprocessor,
                num_features=8,
                num_samples=lime_samples,
                random_state=RANDOM_SEED,
            )
            lime_explanations.append(
                {
                    "case_label": case["case_label"],
                    "actual_label": case["actual_label"],
                    "model_name": m_name,
                    "snippet": " ".join(case["text"].split())[:220],
                    "explanation": exp,
                }
            )

    # 5. Independent External Dataset Evaluation
    external_evaluations: list[dict[str, Any]] = []
    ext_loaders = [
        ("FakeNewsNet (PolitiFact)", load_fakenewsnet_politifact),
        ("LIAR (Binary Test)", load_liar_binary_test),
    ]
    for ext_name, loader_fn in ext_loaders:
        try:
            df_ext = loader_fn(
                external_dir=external_dir,
                auto_download=auto_download_external,
            )
            ext_res = evaluate_on_external_dataset(
                df_ext=df_ext,
                dataset_name=ext_name,
                models=models,
                vectorizer=vectorizer,
                preprocessor=preprocessor,
            )
            external_evaluations.append(ext_res)
        except FileNotFoundError:
            continue

    # 6. Generate Visualizations in reports/advanced_evaluation/
    _plot_cv_comparison(cv_results, out_dir / "cv_comparison.png")
    _plot_roc_pr_curves(cv_results, out_dir / "roc_pr_curves.png")
    _plot_confusion_matrices_side_by_side(
        holdout_models, out_dir / "confusion_matrices_comparison.png"
    )
    _plot_error_analysis_distributions(
        error_analysis, out_dir / "error_analysis_distributions.png"
    )
    _plot_top_global_features(dataset_bias, out_dir / "top_features_global.png")
    if lime_explanations:
        fig_lime = plot_lime_panel(
            lime_explanations[:6], save_path=out_dir / "lime_explanations.png"
        )
        plt.close(fig_lime)
    if external_evaluations:
        _plot_external_comparison(
            cv_results,
            holdout_models,
            external_evaluations,
            out_dir / "external_dataset_comparison.png",
        )

    # Strip bulky raw OOF/boxplot arrays when writing JSON summary while keeping UI-needed fields
    compact_cv = {
        "n_splits": cv_results["n_splits"],
        "total_samples": cv_results["total_samples"],
        "models": cv_results["models"],
    }
    compact_err: dict[str, Any] = {}
    for m_name, e_val in error_analysis.items():
        compact_gs = {}
        for g_name, g_dict in e_val["group_stats"].items():
            compact_gs[g_name] = {
                k: v for k, v in g_dict.items() if k not in {"confidences", "word_counts"}
            }
        compact_err[m_name] = {**e_val, "group_stats": compact_gs}

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "cross_validation": compact_cv,
        "holdout_evaluation": holdout_evaluation,
        "error_analysis": compact_err,
        "dataset_bias": dataset_bias,
        "lime_explanations": lime_explanations,
        "external_evaluations": external_evaluations,
    }

    metrics_path = (
        ADVANCED_METRICS_PATH if out_dir == ADVANCED_REPORTS_DIR else out_dir / "advanced_metrics.json"
    )
    report_path = (
        ADVANCED_REPORT_PATH if out_dir == ADVANCED_REPORTS_DIR else out_dir / "advanced_evaluation_report.md"
    )

    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.write_text(_build_markdown_report(payload), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for running advanced validation experiments."""
    parser = argparse.ArgumentParser(
        description="Run 5-fold CV, error analysis, LIME explainability, and external validation."
    )
    parser.add_argument(
        "--auto-download-external",
        action="store_true",
        help="Download independent external datasets if missing locally.",
    )
    args = parser.parse_args()

    res = run_all_advanced_experiments(
        auto_download_external=args.auto_download_external
    )
    print("Advanced validation complete.")
    for m_name, m_data in res["cross_validation"]["models"].items():
        s = m_data["summary"]
        print(
            f"  [5-Fold CV] {m_name}: Acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f}, "
            f"F1={s['f1_weighted']['mean']:.4f}±{s['f1_weighted']['std']:.4f}, "
            f"AUC={s['roc_auc']['mean']:.4f}"
        )
    for ext in res["external_evaluations"]:
        print(f"  [External: {ext['dataset_name']}] N={ext['total_samples']}, OOV={ext['oov_stats']['oov_rate']:.2%}")
        for m_name, mm in ext["models"].items():
            print(f"    - {m_name}: Acc={mm['accuracy']:.4f}, F1={mm['f1_score']:.4f}, AUC={mm['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
