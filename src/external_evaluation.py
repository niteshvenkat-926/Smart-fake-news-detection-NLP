"""
External Dataset Evaluation Module for Smart Fake News Detection.

Evaluates models trained on the internal corpus (George McIntire's
fake_or_real_news.csv) against genuinely independent public fake news
benchmarks to measure cross-domain generalization and OOV vocabulary shift:
  1. FakeNewsNet (PolitiFact subset: politifact_fake.csv & politifact_real.csv)
  2. LIAR Benchmark (test.tsv, binary subset of true/mostly-true vs false/pants-fire)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from config import EXTERNAL_DATA_DIR
from src.evaluation import compute_metrics
from src.preprocessing import TextPreprocessor

FAKENEWSNET_URLS = {
    "fake": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv",
    "real": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv",
}

LIAR_TEST_URL = (
    "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/test.tsv"
)

LIAR_COLUMNS = [
    "id",
    "label_raw",
    "statement",
    "subject",
    "speaker",
    "job",
    "state",
    "party",
    "barely_true_c",
    "false_c",
    "half_true_c",
    "mostly_true_c",
    "pants_on_fire_c",
    "venue",
]


def load_fakenewsnet_politifact(
    external_dir: Path | str = EXTERNAL_DATA_DIR,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Load and standardize the independent FakeNewsNet PolitiFact dataset."""
    ext_dir = Path(external_dir)
    fake_path = ext_dir / "politifact_fake.csv"
    real_path = ext_dir / "politifact_real.csv"

    if (not fake_path.exists() or not real_path.exists()) and auto_download:
        ext_dir.mkdir(parents=True, exist_ok=True)
        for key, target in (("fake", fake_path), ("real", real_path)):
            resp = requests.get(FAKENEWSNET_URLS[key], timeout=60)
            resp.raise_for_status()
            target.write_bytes(resp.content)

    if not fake_path.exists() or not real_path.exists():
        raise FileNotFoundError(
            f"FakeNewsNet PolitiFact files not found in {ext_dir}."
        )

    df_fake = pd.read_csv(fake_path)
    df_fake["label"] = 0
    df_fake["label_text"] = "FAKE"

    df_real = pd.read_csv(real_path)
    df_real["label"] = 1
    df_real["label_text"] = "REAL"

    combined = pd.concat([df_fake, df_real], ignore_index=True)
    combined["content"] = combined["title"].fillna("").astype(str).str.strip()
    combined = combined[combined["content"].str.len() > 0].reset_index(drop=True)
    return combined[["content", "label", "label_text"]]


def load_liar_binary_test(
    external_dir: Path | str = EXTERNAL_DATA_DIR,
    auto_download: bool = False,
) -> pd.DataFrame:
    """
    Load the LIAR test split and extract unambiguous binary claims:
      - REAL (1): 'true', 'mostly-true'
      - FAKE (0): 'false', 'pants-fire'
    Intermediate grades ('half-true', 'barely-true') are excluded to maintain
    clear binary ground truth compatibility.
    """
    ext_dir = Path(external_dir)
    liar_path = ext_dir / "liar_test.tsv"

    if not liar_path.exists() and auto_download:
        ext_dir.mkdir(parents=True, exist_ok=True)
        resp = requests.get(LIAR_TEST_URL, timeout=60)
        resp.raise_for_status()
        liar_path.write_bytes(resp.content)

    if not liar_path.exists():
        raise FileNotFoundError(f"LIAR test file not found at {liar_path}.")

    df = pd.read_csv(liar_path, sep="\t", header=None, names=LIAR_COLUMNS)
    label_map = {
        "true": 1,
        "mostly-true": 1,
        "false": 0,
        "pants-fire": 0,
    }
    df["label"] = df["label_raw"].astype(str).str.strip().str.lower().map(label_map)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["label_text"] = df["label"].map({0: "FAKE", 1: "REAL"})
    df["content"] = df["statement"].fillna("").astype(str).str.strip()
    df = df[df["content"].str.len() > 0].reset_index(drop=True)
    return df[["content", "label", "label_text"]]


def compute_oov_rate(cleaned_texts: list[str] | pd.Series, vectorizer: Any) -> dict[str, Any]:
    """Compute token-level Out-Of-Vocabulary (OOV) rate against fitted TF-IDF vocabulary."""
    vocab = vectorizer.vocabulary_
    total_tokens = 0
    oov_tokens = 0
    zero_overlap_docs = 0

    for txt in cleaned_texts:
        tokens = str(txt).split()
        total_tokens += len(tokens)
        in_vocab = sum(1 for tok in tokens if tok in vocab)
        oov_tokens += len(tokens) - in_vocab
        if in_vocab == 0:
            zero_overlap_docs += 1

    oov_rate = (oov_tokens / total_tokens) if total_tokens > 0 else 0.0
    n_docs = len(cleaned_texts)
    return {
        "total_tokens": int(total_tokens),
        "oov_tokens": int(oov_tokens),
        "oov_rate": round(float(oov_rate), 4),
        "zero_overlap_docs": int(zero_overlap_docs),
        "zero_overlap_pct": round((zero_overlap_docs / n_docs * 100.0) if n_docs else 0.0, 2),
    }


def evaluate_on_external_dataset(
    df_ext: pd.DataFrame,
    dataset_name: str,
    models: dict[str, Any],
    vectorizer: Any,
    preprocessor: TextPreprocessor | None = None,
) -> dict[str, Any]:
    """Evaluate pre-trained models on an independent external dataset without refitting."""
    prep = preprocessor or TextPreprocessor()
    cleaned = df_ext["content"].apply(prep.preprocess)

    valid_mask = cleaned.str.len() > 0
    df_valid = df_ext.loc[valid_mask].reset_index(drop=True)
    X_clean = cleaned.loc[valid_mask].reset_index(drop=True)
    y_true = df_valid["label"].astype(int).to_numpy()

    X_vec = vectorizer.transform(X_clean)
    oov_stats = compute_oov_rate(X_clean, vectorizer)
    word_counts = df_valid["content"].astype(str).str.split().str.len()

    model_results: dict[str, Any] = {}
    for model_name, clf in models.items():
        y_pred = clf.predict(X_vec)
        y_prob_real = clf.predict_proba(X_vec)[:, 1]
        metrics = compute_metrics(y_true, y_pred)
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob_real)), 4)
        model_results[model_name] = metrics

    return {
        "dataset_name": dataset_name,
        "total_samples": int(len(df_valid)),
        "fake_count": int((y_true == 0).sum()),
        "real_count": int((y_true == 1).sum()),
        "avg_word_count": round(float(word_counts.mean()), 2) if len(df_valid) else 0.0,
        "oov_stats": oov_stats,
        "models": model_results,
    }
