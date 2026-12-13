"""Tests for 5-fold stratified CV, FP/FN error analysis, dataset bias, and report pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.advanced_validation import (
    analyze_dataset_bias,
    analyze_false_positives_and_negatives,
    run_stratified_cross_validation,
)
from src.run_advanced_validation import run_all_advanced_experiments


def _make_synthetic_df(n_per_class: int = 25) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "title": f"Reuters Washington economic policy report {i}",
                "text": f"Federal officials said budget legislation progressed {i}.",
                "content": f"Reuters Washington economic policy report {i} Federal officials said budget legislation progressed {i}.",
                "label": 1,
                "label_text": "REAL",
            }
        )
        rows.append(
            {
                "title": f"Shocking secret conspiracy cure hoax {i}",
                "text": f"Share this viral October hidden truth video now {i}.",
                "content": f"Shocking secret conspiracy cure hoax {i} Share this viral October hidden truth video now {i}.",
                "label": 0,
                "label_text": "FAKE",
            }
        )
    return pd.DataFrame(rows)


class TestAdvancedValidation:
    """Tests for stratified cross-validation, error analysis, and bias diagnostics."""

    def test_five_fold_stratified_cv_metrics_and_oof(self):
        df = _make_synthetic_df(25)
        res = run_stratified_cross_validation(
            X_cleaned=df["content"].str.lower(),
            y=df["label"],
            n_splits=5,
            min_df=1,
        )
        assert res["n_splits"] == 5
        assert res["total_samples"] == 50

        for model_name in ("Logistic Regression", "Multinomial Naive Bayes"):
            m = res["models"][model_name]
            assert len(m["folds"]) == 5
            assert all(f["val_size"] == 10 for f in m["folds"])
            assert 0.0 <= m["summary"]["accuracy"]["mean"] <= 1.0
            assert 0.0 <= m["summary"]["f1_weighted"]["mean"] <= 1.0
            assert 0.0 <= m["summary"]["roc_auc"]["mean"] <= 1.0
            assert "FAKE" in m["oof_metrics"]["classification_report"]
            assert "REAL" in m["oof_metrics"]["classification_report"]
            cm = np.asarray(m["oof_metrics"]["confusion_matrix"])
            assert int(cm.sum()) == 50

    def test_false_positive_and_false_negative_analysis_matches_confusion_matrix(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_pred = [0, 0, 1, 1, 0, 1]  # 1 FP (idx 2), 1 FN (idx 4)
        y_prob = [0.1, 0.2, 0.82, 0.9, 0.15, 0.88]
        raw_texts = [
            "fake article one",
            "fake article two",
            "fake article misclassified as real",
            "real article one",
            "real article misclassified as fake",
            "real article three",
        ]
        clean_texts = raw_texts

        err = analyze_false_positives_and_negatives(
            y_true=y_true,
            y_pred=y_pred,
            y_prob_real=y_prob,
            raw_texts=raw_texts,
            cleaned_texts=clean_texts,
            model_name="Logistic Regression",
        )
        assert err["counts"] == {"TP": 2, "TN": 2, "FP": 1, "FN": 1}
        assert err["total_errors"] == 2
        assert len(err["fp_examples"]) == 1
        assert len(err["fn_examples"]) == 1
        assert err["fp_examples"][0]["actual_label"] == "FAKE"
        assert err["fp_examples"][0]["predicted_label"] == "REAL"
        assert err["fn_examples"][0]["actual_label"] == "REAL"
        assert err["fn_examples"][0]["predicted_label"] == "FAKE"

    def test_dataset_bias_extracts_length_and_top_features(self):
        df = _make_synthetic_df(15)
        vec = TfidfVectorizer(min_df=1)
        X = vec.fit_transform(df["content"].str.lower())
        lr = LogisticRegression(random_state=42).fit(X, df["label"])
        nb = MultinomialNB().fit(X, df["label"])

        bias = analyze_dataset_bias(
            df=df,
            cleaned_texts=df["content"].str.lower(),
            vectorizer=vec,
            lr_model=lr,
            nb_model=nb,
            top_n_features=5,
        )
        assert "FAKE" in bias["length_by_class"]
        assert "REAL" in bias["length_by_class"]
        assert len(bias["artifact_prevalence"]) > 0
        assert len(bias["lr_top_features"]["top_real"]) == 5
        assert len(bias["nb_top_features"]["top_fake"]) == 5

    def test_end_to_end_advanced_orchestrator_in_tmp_path(self, tmp_path: Path):
        df = _make_synthetic_df(20)
        csv_path = tmp_path / "internal.csv"
        df[["title", "text", "label_text"]].rename(columns={"label_text": "label"}).to_csv(
            csv_path, index=False
        )

        ext_dir = tmp_path / "external"
        ext_dir.mkdir()
        pd.DataFrame({"title": ["Fake headline viral hoax", "Fake claim secret"]}).to_csv(
            ext_dir / "politifact_fake.csv", index=False
        )
        pd.DataFrame({"title": ["Reuters economic policy update", "Senate budget vote"]}).to_csv(
            ext_dir / "politifact_real.csv", index=False
        )

        out_dir = tmp_path / "advanced_evaluation"
        payload = run_all_advanced_experiments(
            dataset_path=csv_path,
            external_dir=ext_dir,
            output_dir=out_dir,
            auto_download_external=False,
            n_splits=5,
            lime_samples=100,
        )
        assert (out_dir / "advanced_metrics.json").exists()
        assert (out_dir / "advanced_evaluation_report.md").exists()
        assert (out_dir / "cv_comparison.png").exists()
        assert (out_dir / "roc_pr_curves.png").exists()
        assert (out_dir / "confusion_matrices_comparison.png").exists()
        assert (out_dir / "error_analysis_distributions.png").exists()
        assert (out_dir / "top_features_global.png").exists()
        assert (out_dir / "external_dataset_comparison.png").exists()
        assert len(payload["external_evaluations"]) == 1
