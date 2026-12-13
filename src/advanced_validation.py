"""
Advanced Validation Module for Smart Fake News Detection.

Provides:
- 5-fold stratified cross-validation with strict per-fold TF-IDF fitting
- Detailed false-positive (FP) and false-negative (FN) error analysis
- Empirical dataset bias, length disparity, and top discriminative feature analysis
- ROC and Precision-Recall curve calculations
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

from config import CV_FOLDS, LABEL_MAP, RANDOM_SEED
from src.evaluation import compute_metrics
from src.train import build_tfidf_vectorizer


def _build_candidate_models(random_state: int = RANDOM_SEED) -> dict[str, Any]:
    """Instantiate fresh candidate classifiers for cross-validation."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    }


def run_stratified_cross_validation(
    X_cleaned: pd.Series | list[str],
    y: pd.Series | np.ndarray | list[int],
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_SEED,
    min_df: int = 2,
) -> dict[str, Any]:
    """
    Run n-fold stratified cross-validation with per-fold TF-IDF fitting.

    Fits a fresh TfidfVectorizer strictly inside each training fold to prevent
    data leakage into validation folds.

    Returns:
        Dictionary with per-fold scores, mean/std summaries, aggregated out-of-fold
        (OOF) classification metrics, and ROC/PR curve data for both models.
    """
    X_arr = np.asarray(list(X_cleaned), dtype=object)
    y_arr = np.asarray(list(y), dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    model_names = list(_build_candidate_models(random_state).keys())
    fold_records: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    oof_preds: dict[str, np.ndarray] = {
        m: np.zeros(len(y_arr), dtype=int) for m in model_names
    }
    oof_probs: dict[str, np.ndarray] = {
        m: np.zeros(len(y_arr), dtype=float) for m in model_names
    }

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), start=1):
        X_train_fold = X_arr[train_idx]
        X_val_fold = X_arr[val_idx]
        y_train_fold = y_arr[train_idx]
        y_val_fold = y_arr[val_idx]

        effective_min_df = min_df if len(X_train_fold) >= 20 else 1
        vectorizer = build_tfidf_vectorizer(min_df=effective_min_df)
        X_train_vec = vectorizer.fit_transform(X_train_fold)
        X_val_vec = vectorizer.transform(X_val_fold)

        fold_models = _build_candidate_models(random_state)
        for name, clf in fold_models.items():
            clf.fit(X_train_vec, y_train_fold)
            preds = clf.predict(X_val_vec)
            probs_real = clf.predict_proba(X_val_vec)[:, 1]

            oof_preds[name][val_idx] = preds
            oof_probs[name][val_idx] = probs_real

            fold_records[name].append(
                {
                    "fold": fold_idx,
                    "train_size": int(len(train_idx)),
                    "val_size": int(len(val_idx)),
                    "vocab_size": int(len(vectorizer.vocabulary_)),
                    "accuracy": round(float(accuracy_score(y_val_fold, preds)), 4),
                    "precision_weighted": round(
                        float(precision_score(y_val_fold, preds, average="weighted", zero_division=0)),
                        4,
                    ),
                    "recall_weighted": round(
                        float(recall_score(y_val_fold, preds, average="weighted", zero_division=0)),
                        4,
                    ),
                    "f1_weighted": round(
                        float(f1_score(y_val_fold, preds, average="weighted", zero_division=0)),
                        4,
                    ),
                    "f1_macro": round(
                        float(f1_score(y_val_fold, preds, average="macro", zero_division=0)),
                        4,
                    ),
                    "roc_auc": round(float(roc_auc_score(y_val_fold, probs_real)), 4),
                }
            )

    summary_by_model: dict[str, dict[str, Any]] = {}
    roc_pr_curves: dict[str, dict[str, Any]] = {}
    metric_keys = [
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "f1_macro",
        "roc_auc",
    ]

    for name in model_names:
        folds = fold_records[name]
        agg_stats: dict[str, dict[str, float]] = {}
        for k in metric_keys:
            vals = [f[k] for f in folds]
            agg_stats[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }

        oof_metrics = compute_metrics(y_arr, oof_preds[name])
        fpr, tpr, _ = roc_curve(y_arr, oof_probs[name])
        prec_curve, rec_curve, _ = precision_recall_curve(y_arr, oof_probs[name])
        oof_roc_auc = float(roc_auc_score(y_arr, oof_probs[name]))
        oof_pr_auc = float(average_precision_score(y_arr, oof_probs[name]))

        summary_by_model[name] = {
            "folds": folds,
            "summary": agg_stats,
            "oof_metrics": oof_metrics,
            "oof_roc_auc": round(oof_roc_auc, 4),
            "oof_pr_auc": round(oof_pr_auc, 4),
        }
        roc_pr_curves[name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "roc_auc": round(oof_roc_auc, 4),
            "precision_curve": prec_curve.tolist(),
            "recall_curve": rec_curve.tolist(),
            "pr_auc": round(oof_pr_auc, 4),
        }

    return {
        "n_splits": n_splits,
        "total_samples": int(len(y_arr)),
        "models": summary_by_model,
        "roc_pr_curves": roc_pr_curves,
        "oof_predictions": {m: oof_preds[m].tolist() for m in model_names},
        "oof_probabilities": {m: oof_probs[m].tolist() for m in model_names},
    }


def analyze_false_positives_and_negatives(
    y_true: Any,
    y_pred: Any,
    y_prob_real: Any,
    raw_texts: list[str] | pd.Series,
    cleaned_texts: list[str] | pd.Series,
    model_name: str,
    top_n_examples: int = 5,
    top_n_terms: int = 15,
) -> dict[str, Any]:
    """
    Perform granular False-Positive and False-Negative error analysis.

    Convention:
        0 = FAKE (negative class)
        1 = REAL (positive class)
        False Positive (FP): Actual = FAKE (0), Predicted = REAL (1)
        False Negative (FN): Actual = REAL (1), Predicted = FAKE (0)
    """
    y_t = np.asarray(list(y_true), dtype=int)
    y_p = np.asarray(list(y_pred), dtype=int)
    p_real = np.asarray(list(y_prob_real), dtype=float)
    raw_list = list(raw_texts)
    clean_list = list(cleaned_texts)

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    total = len(y_t)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # Confidence of the predicted class for every sample
    pred_conf = np.where(y_p == 1, p_real, 1.0 - p_real)
    word_counts = np.array([len(str(txt).split()) for txt in raw_list], dtype=int)

    groups = {
        "TP": (y_t == 1) & (y_p == 1),
        "TN": (y_t == 0) & (y_p == 0),
        "FP": (y_t == 0) & (y_p == 1),
        "FN": (y_t == 1) & (y_p == 0),
    }

    group_stats: dict[str, dict[str, Any]] = {}
    for gname, mask in groups.items():
        count = int(mask.sum())
        if count > 0:
            confs = pred_conf[mask]
            wcs = word_counts[mask]
            group_stats[gname] = {
                "count": count,
                "mean_confidence": round(float(np.mean(confs)), 4),
                "median_confidence": round(float(np.median(confs)), 4),
                "max_confidence": round(float(np.max(confs)), 4),
                "high_confidence_count_ge_75": int(np.sum(confs >= 0.75)),
                "mean_word_count": round(float(np.mean(wcs)), 1),
                "median_word_count": round(float(np.median(wcs)), 1),
                "confidences": [round(float(c), 4) for c in confs],
                "word_counts": [int(w) for w in wcs],
            }
        else:
            group_stats[gname] = {
                "count": 0,
                "mean_confidence": 0.0,
                "median_confidence": 0.0,
                "max_confidence": 0.0,
                "high_confidence_count_ge_75": 0,
                "mean_word_count": 0.0,
                "median_word_count": 0.0,
                "confidences": [],
                "word_counts": [],
            }

    def _top_tokens(mask: np.ndarray) -> list[tuple[str, int]]:
        counter: Counter[str] = Counter()
        for idx in np.where(mask)[0]:
            counter.update(str(clean_list[idx]).split())
        return counter.most_common(top_n_terms)

    def _representative_examples(mask: np.ndarray) -> list[dict[str, Any]]:
        indices = np.where(mask)[0]
        # Sort descending by model confidence to highlight confident misclassifications
        sorted_idx = sorted(indices, key=lambda i: float(pred_conf[i]), reverse=True)
        examples: list[dict[str, Any]] = []
        for idx in sorted_idx[:top_n_examples]:
            snippet = " ".join(str(raw_list[idx]).split())
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            examples.append(
                {
                    "index": int(idx),
                    "actual_label": LABEL_MAP[int(y_t[idx])],
                    "predicted_label": LABEL_MAP[int(y_p[idx])],
                    "confidence": round(float(pred_conf[idx]), 4),
                    "word_count": int(word_counts[idx]),
                    "snippet": snippet,
                }
            )
        return examples

    return {
        "model_name": model_name,
        "total_samples": total,
        "counts": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "total_errors": fp + fn,
        "error_rate": round((fp + fn) / total, 4) if total > 0 else 0.0,
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "group_stats": group_stats,
        "top_fp_terms": _top_tokens(groups["FP"]),
        "top_fn_terms": _top_tokens(groups["FN"]),
        "fp_examples": _representative_examples(groups["FP"]),
        "fn_examples": _representative_examples(groups["FN"]),
    }


def analyze_dataset_bias(
    df: pd.DataFrame,
    cleaned_texts: pd.Series | list[str],
    vectorizer: Any,
    lr_model: LogisticRegression,
    nb_model: MultinomialNB,
    top_n_features: int = 15,
) -> dict[str, Any]:
    """
    Quantify structural dataset biases (length disparity, publisher/dateline cues,
    temporal/political cues) and extract top discriminative features per model.
    """
    work_df = df.copy()
    work_df["word_count"] = work_df["content"].astype(str).str.split().str.len()
    work_df["cleaned"] = list(cleaned_texts)

    # 1. Class & length bias
    length_by_class: dict[str, dict[str, float]] = {}
    for label_val, label_name in LABEL_MAP.items():
        sub = work_df[work_df["label"] == label_val]["word_count"]
        length_by_class[label_name] = {
            "count": int(len(sub)),
            "mean_words": round(float(sub.mean()), 2) if len(sub) else 0.0,
            "median_words": round(float(sub.median()), 2) if len(sub) else 0.0,
            "std_words": round(float(sub.std(ddof=1)), 2) if len(sub) > 1 else 0.0,
            "short_articles_lt_100_words": int((sub < 100).sum()),
            "long_articles_gt_1000_words": int((sub > 1000).sum()),
        }

    # 2. Source / political / media artifact prevalence across classes
    probe_terms = [
        "reuters",
        "washington",
        "said",
        "trump",
        "clinton",
        "hillary",
        "obama",
        "gop",
        "republican",
        "democrat",
        "october",
        "november",
        "2016",
        "share",
        "video",
        "image",
        "wire",
        "source",
    ]
    lower_raw = work_df["content"].astype(str).str.lower()
    artifact_prevalence: list[dict[str, Any]] = []
    fake_mask = work_df["label"] == 0
    real_mask = work_df["label"] == 1
    n_fake = max(int(fake_mask.sum()), 1)
    n_real = max(int(real_mask.sum()), 1)

    for term in probe_terms:
        has_term = lower_raw.str.contains(rf"\b{term}\b", regex=True)
        fake_pct = float((has_term & fake_mask).sum()) / n_fake * 100.0
        real_pct = float((has_term & real_mask).sum()) / n_real * 100.0
        artifact_prevalence.append(
            {
                "term": term,
                "fake_pct": round(fake_pct, 2),
                "real_pct": round(real_pct, 2),
                "abs_diff_pct": round(abs(real_pct - fake_pct), 2),
            }
        )
    artifact_prevalence.sort(key=lambda r: r["abs_diff_pct"], reverse=True)

    # 3. Top discriminative features from Logistic Regression & Multinomial NB
    feature_names = np.asarray(vectorizer.get_feature_names_out())

    lr_coefs = lr_model.coef_[0]
    lr_top_real_idx = np.argsort(lr_coefs)[-top_n_features:][::-1]
    lr_top_fake_idx = np.argsort(lr_coefs)[:top_n_features]

    lr_features = {
        "top_real": [
            {"feature": str(feature_names[i]), "weight": round(float(lr_coefs[i]), 4)}
            for i in lr_top_real_idx
        ],
        "top_fake": [
            {"feature": str(feature_names[i]), "weight": round(float(lr_coefs[i]), 4)}
            for i in lr_top_fake_idx
        ],
    }

    # Log-odds ratio for Multinomial Naive Bayes: log P(w | REAL) - log P(w | FAKE)
    nb_log_odds = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    nb_top_real_idx = np.argsort(nb_log_odds)[-top_n_features:][::-1]
    nb_top_fake_idx = np.argsort(nb_log_odds)[:top_n_features]

    nb_features = {
        "top_real": [
            {"feature": str(feature_names[i]), "log_odds": round(float(nb_log_odds[i]), 4)}
            for i in nb_top_real_idx
        ],
        "top_fake": [
            {"feature": str(feature_names[i]), "log_odds": round(float(nb_log_odds[i]), 4)}
            for i in nb_top_fake_idx
        ],
    }

    return {
        "length_by_class": length_by_class,
        "artifact_prevalence": artifact_prevalence,
        "lr_top_features": lr_features,
        "nb_top_features": nb_features,
    }
