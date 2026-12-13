"""Unit tests for dataset loading, normalization, and error handling."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data_loader import download_dataset, get_dataset_summary, load_dataset


class TestDataLoader:
    """Tests for dataset loading, schema normalization, and missing-file errors."""

    def test_missing_dataset_raises_file_not_found(self, tmp_path: Path):
        missing_file = tmp_path / "nonexistent_dataset.csv"
        with pytest.raises(FileNotFoundError):
            load_dataset(dataset_path=missing_file, auto_download=False)

    def test_load_unified_csv_dataset(self, tmp_path: Path):
        csv_path = tmp_path / "sample_news.csv"
        sample_df = pd.DataFrame(
            {
                "title": [
                    "Central bank keeps rates unchanged",
                    "Aliens endorse secret cure online",
                ],
                "text": [
                    "Policymakers released their quarterly economic outlook.",
                    "Unverified blog posts claim miracle water heals all.",
                ],
                "label": ["REAL", "FAKE"],
            }
        )
        sample_df.to_csv(csv_path, index=False)

        loaded = load_dataset(dataset_path=csv_path)
        assert len(loaded) == 2
        assert list(loaded["label"]) == [1, 0]
        assert list(loaded["label_text"]) == ["REAL", "FAKE"]
        assert "content" in loaded.columns
        assert "Central bank keeps rates unchanged" in loaded.loc[0, "content"]

    def test_load_invalid_schema_raises_value_error(self, tmp_path: Path):
        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"author": ["Alice"], "date": ["2026-01-01"]}).to_csv(
            bad_csv, index=False
        )
        with pytest.raises(ValueError):
            load_dataset(dataset_path=bad_csv)

    def test_dataset_summary_statistics(self, tmp_path: Path):
        csv_path = tmp_path / "summary.csv"
        pd.DataFrame(
            {
                "text": ["Short real news update", "Fake sensational rumor story today"],
                "label": [1, 0],
            }
        ).to_csv(csv_path, index=False)

        df = load_dataset(dataset_path=csv_path)
        summary = get_dataset_summary(df)
        assert summary["total_articles"] == 2
        assert summary["real_count"] == 1
        assert summary["fake_count"] == 1
        assert summary["avg_word_count"] > 0

    def test_download_dataset_with_mocked_http(self, tmp_path: Path):
        mock_csv = b"Unnamed: 0,title,text,label\n0,Headline One,Body text one,REAL\n1,Headline Two,Body text two,FAKE\n"
        mock_resp = MagicMock()
        mock_resp.content = mock_csv
        mock_resp.raise_for_status.return_value = None

        dest = tmp_path / "downloaded.csv"
        with patch("src.data_loader.requests.get", return_value=mock_resp) as mock_get:
            out_path = download_dataset(destination=dest)

        mock_get.assert_called_once()
        assert out_path.exists()
        df = pd.read_csv(out_path)
        assert "Unnamed: 0" not in df.columns
        assert len(df) == 2
