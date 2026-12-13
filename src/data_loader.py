"""
Dataset Loading and Preparation Module for Smart Fake News Detection.

Supports loading a unified CSV dataset (such as George McIntire's public
fake_or_real_news.csv) or split Fake.csv / True.csv files, with optional
automated downloading from public GitHub mirrors.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from config import (
    DATA_DIR,
    DEFAULT_DATASET_PATH,
    FAKE_CSV_PATH,
    LABEL_MAP,
    REVERSE_LABEL_MAP,
    TRUE_CSV_PATH,
)

# Public mirrors of George McIntire's fake_or_real_news dataset (~6,335 articles)
PUBLIC_DATASET_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv",
    "https://raw.githubusercontent.com/joolsa/fake_real_news_dataset/master/fake_or_real_news.csv.zip",
)


def download_dataset(
    destination: Path | str = DEFAULT_DATASET_PATH,
    timeout: int = 60,
) -> Path:
    """
    Download the public fake_or_real_news dataset to the local data directory.

    Args:
        destination: Target CSV file path.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the saved CSV dataset.

    Raises:
        RuntimeError: If all public mirrors fail to download.
    """
    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    for url in PUBLIC_DATASET_URLS:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                    if not csv_names:
                        raise ValueError(f"No CSV file found inside archive from {url}")
                    with zf.open(csv_names[0]) as csv_file:
                        df = pd.read_csv(csv_file)
            else:
                df = pd.read_csv(io.BytesIO(response.content))

            # Clean unnamed index column if present
            unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed")]
            if unnamed_cols:
                df = df.drop(columns=unnamed_cols)

            df.to_csv(dest_path, index=False)
            return dest_path
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Failed to download fake news dataset from public mirrors:\n"
        + "\n".join(errors)
    )


def _normalize_label(val: Any) -> int | None:
    """Map raw label representations to integer 0 (FAKE) or 1 (REAL)."""
    if pd.isna(val):
        return None
    if isinstance(val, (int, float)) and int(val) in LABEL_MAP:
        return int(val)

    text_val = str(val).strip().upper()
    if text_val in REVERSE_LABEL_MAP:
        return REVERSE_LABEL_MAP[text_val]
    if text_val in {"0", "FALSE"}:
        return 0
    if text_val in {"1", "TRUE"}:
        return 1
    return None


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, normalize labels, and build combined content."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    # Support either ('title' + 'text'), ('text'), or ('content')
    if "content" in df.columns:
        df["content"] = df["content"].fillna("").astype(str)
        if "title" not in df.columns:
            df["title"] = ""
        if "text" not in df.columns:
            df["text"] = df["content"]
    elif "text" in df.columns and "title" in df.columns:
        df["title"] = df["title"].fillna("").astype(str)
        df["text"] = df["text"].fillna("").astype(str)
        df["content"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()
    elif "text" in df.columns:
        df["title"] = ""
        df["text"] = df["text"].fillna("").astype(str)
        df["content"] = df["text"].str.strip()
    elif "title" in df.columns:
        df["title"] = df["title"].fillna("").astype(str)
        df["text"] = df["title"]
        df["content"] = df["title"].str.strip()
    else:
        raise ValueError(
            "Dataset must contain at least a 'text', 'title', or 'content' column."
        )

    df["label"] = df["label"].apply(_normalize_label)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["label_text"] = df["label"].map(LABEL_MAP)

    # Drop empty content rows
    df = df[df["content"].str.strip().str.len() > 0].copy()
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset contains no valid rows after cleaning.")

    return df


def load_dataset(
    dataset_path: Path | str | None = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """
    Load and standardize the fake news dataset.

    Resolution order when dataset_path is None:
      1. DEFAULT_DATASET_PATH (data/fake_news_dataset.csv)
      2. Pair of FAKE_CSV_PATH (data/Fake.csv) and TRUE_CSV_PATH (data/True.csv)
      3. Any other .csv file in DATA_DIR
      4. Download automatically if auto_download=True

    Args:
        dataset_path: Explicit path to a CSV dataset file.
        auto_download: Whether to download the public dataset if none exists locally.

    Returns:
        Standardized DataFrame with columns ['title', 'text', 'content', 'label', 'label_text'].

    Raises:
        FileNotFoundError: If no dataset file is found and auto_download is False.
        ValueError: If dataset schema or contents are invalid.
    """
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_df = pd.read_csv(path)
        return _clean_dataframe(raw_df)

    if DEFAULT_DATASET_PATH.exists():
        raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
        return _clean_dataframe(raw_df)

    if FAKE_CSV_PATH.exists() and TRUE_CSV_PATH.exists():
        fake_df = pd.read_csv(FAKE_CSV_PATH)
        fake_df["label"] = 0
        true_df = pd.read_csv(TRUE_CSV_PATH)
        true_df["label"] = 1
        combined = pd.concat([fake_df, true_df], ignore_index=True)
        return _clean_dataframe(combined)

    if DATA_DIR.exists():
        csv_files = sorted(DATA_DIR.glob("*.csv"))
        if csv_files:
            raw_df = pd.read_csv(csv_files[0])
            return _clean_dataframe(raw_df)

    if auto_download:
        downloaded = download_dataset(DEFAULT_DATASET_PATH)
        raw_df = pd.read_csv(downloaded)
        return _clean_dataframe(raw_df)

    raise FileNotFoundError(
        f"No dataset found in {DATA_DIR}. Run training with auto-download or place "
        f"a CSV file at {DEFAULT_DATASET_PATH}."
    )


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return descriptive statistics for a loaded fake news DataFrame."""
    label_counts = df["label_text"].value_counts().to_dict() if "label_text" in df.columns else {}
    word_counts = df["content"].str.split().str.len()
    return {
        "total_articles": int(len(df)),
        "fake_count": int(label_counts.get("FAKE", 0)),
        "real_count": int(label_counts.get("REAL", 0)),
        "avg_word_count": round(float(word_counts.mean()), 2) if len(df) > 0 else 0.0,
        "min_word_count": int(word_counts.min()) if len(df) > 0 else 0,
        "max_word_count": int(word_counts.max()) if len(df) > 0 else 0,
    }
