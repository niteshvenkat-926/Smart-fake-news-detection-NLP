"""Tests for independent external dataset loading, OOV diagnostics, and evaluation."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.external_evaluation import (
    compute_oov_rate,
    evaluate_on_external_dataset,
    load_fakenewsnet_politifact,
    load_liar_binary_test,
)


class TestExternalEvaluation:
    """Tests for FakeNewsNet, LIAR, OOV calculation, and missing-file handling."""

    def test_load_fakenewsnet_politifact_from_csvs(self, tmp_path: Path):
        pd.DataFrame({"title": ["Hoax story one", "Fake claim two"]}).to_csv(
            tmp_path / "politifact_fake.csv", index=False
        )
        pd.DataFrame({"title": ["Official senate report", "Economic bill passed"]}).to_csv(
            tmp_path / "politifact_real.csv", index=False
        )

        df = load_fakenewsnet_politifact(external_dir=tmp_path, auto_download=False)
        assert len(df) == 4
        assert set(df["label"]) == {0, 1}

    def test_load_liar_binary_test_filters_ambiguous_labels(self, tmp_path: Path):
        rows = [
            ["1.json", "true", "Federal budget grew by two percent."],
            ["2.json", "mostly-true", "Inflation declined last quarter."],
            ["3.json", "half-true", "Ambiguous statement excluded."],
            ["4.json", "barely-true", "Another intermediate statement excluded."],
            ["5.json", "false", "Fabricated claim about tax rates."],
            ["6.json", "pants-fire", "Completely false viral claim."],
        ]
        padded_rows = [r + [""] * 11 for r in rows]
        pd.DataFrame(padded_rows).to_csv(
            tmp_path / "liar_test.tsv", sep="\t", header=False, index=False
        )

        df = load_liar_binary_test(external_dir=tmp_path, auto_download=False)
        assert len(df) == 4
        assert list(df["label"]) == [1, 1, 0, 0]

    def test_missing_external_files_raise_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_fakenewsnet_politifact(external_dir=tmp_path, auto_download=False)
        with pytest.raises(FileNotFoundError):
            load_liar_binary_test(external_dir=tmp_path, auto_download=False)

    def test_compute_oov_rate_and_external_evaluation(self):
        train_texts = ["federal policy budget", "shocking conspiracy hoax"]
        train_y = [1, 0]
        vec = TfidfVectorizer()
        X_tr = vec.fit_transform(train_texts)
        models = {
            "Logistic Regression": LogisticRegression(random_state=42).fit(X_tr, train_y),
            "Multinomial Naive Bayes": MultinomialNB().fit(X_tr, train_y),
        }

        oov = compute_oov_rate(["federal unknownword", "completelynewtoken"], vec)
        assert oov["total_tokens"] == 3
        assert oov["oov_tokens"] == 2
        assert oov["zero_overlap_docs"] == 1

        ext_df = pd.DataFrame(
            {
                "content": [
                    "Federal budget policy passed today",
                    "Shocking hoax conspiracy viral claim",
                    "Federal policy update",
                    "Viral hoax rumor",
                ],
                "label": [1, 0, 1, 0],
                "label_text": ["REAL", "FAKE", "REAL", "FAKE"],
            }
        )
        res = evaluate_on_external_dataset(
            df_ext=ext_df,
            dataset_name="Synthetic External",
            models=models,
            vectorizer=vec,
        )
        assert res["total_samples"] == 4
        assert "Logistic Regression" in res["models"]
        assert "Multinomial Naive Bayes" in res["models"]
        assert "roc_auc" in res["models"]["Logistic Regression"]
