"""
NLP Preprocessing Module for Smart Fake News Detection.

Provides text normalization, punctuation and special character removal,
tokenization, stop-word removal, and lemmatization/stemming using NLTK,
with graceful offline fallbacks if NLTK data packages are unavailable.
"""

from __future__ import annotations

import re
import string
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Minimal built-in stopword fallback in case NLTK corpora are not yet downloaded
_FALLBACK_STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS)


def ensure_nltk_resources(download_if_missing: bool = True) -> dict[str, bool]:
    """Ensure required NLTK corpora and tokenizers are available locally."""
    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    status: dict[str, bool] = {}
    for pkg, resource_path in resources.items():
        try:
            try:
                nltk.data.find(resource_path)
            except LookupError:
                nltk.data.find(f"{resource_path}.zip")
            status[pkg] = True
        except LookupError:
            if download_if_missing:
                try:
                    nltk.download(pkg, quiet=True)
                    try:
                        nltk.data.find(resource_path)
                    except LookupError:
                        nltk.data.find(f"{resource_path}.zip")
                    status[pkg] = True
                except Exception:
                    status[pkg] = False
            else:
                status[pkg] = False
    return status


class TextPreprocessor:
    """Configurable NLP text preprocessing pipeline."""

    def __init__(
        self,
        use_lemmatization: bool = True,
        use_stemming: bool = False,
        remove_stopwords: bool = True,
        min_token_length: int = 2,
    ) -> None:
        if use_lemmatization and use_stemming:
            raise ValueError("Choose either lemmatization or stemming, not both.")

        self.use_lemmatization = use_lemmatization
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

        ensure_nltk_resources(download_if_missing=False)

        self._lemmatizer: WordNetLemmatizer | None = (
            WordNetLemmatizer() if use_lemmatization else None
        )
        self._stemmer: PorterStemmer | None = (
            PorterStemmer() if use_stemming else None
        )
        self._stopwords = self._load_stopwords()

    @staticmethod
    def _load_stopwords() -> frozenset[str]:
        try:
            return frozenset(stopwords.words("english"))
        except LookupError:
            return _FALLBACK_STOPWORDS

    @staticmethod
    def to_lowercase(text: str) -> str:
        """Convert input text to lowercase."""
        return text.lower()

    @staticmethod
    def remove_punctuation_and_special_chars(text: str) -> str:
        """Remove URLs, HTML tags, numbers, punctuation, and special characters."""
        # Remove URLs
        cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # Remove HTML tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        # Keep only lowercase English letters and whitespace
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
        # Collapse repeated whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Tokenize text into words using NLTK word_tokenize with regex fallback."""
        if not text:
            return []
        try:
            return word_tokenize(text)
        except LookupError:
            return re.findall(r"[a-z]+", text)

    def remove_stop_words(self, tokens: list[str]) -> list[str]:
        """Filter out stop words and tokens shorter than min_token_length."""
        return [
            tok
            for tok in tokens
            if len(tok) >= self.min_token_length
            and (not self.remove_stopwords or tok not in self._stopwords)
        ]

    def normalize_tokens(self, tokens: list[str]) -> list[str]:
        """Apply lemmatization or stemming to tokens."""
        if self._lemmatizer is not None:
            try:
                return [self._lemmatizer.lemmatize(tok) for tok in tokens]
            except LookupError:
                # Fallback if WordNet corpus is unavailable offline
                fallback_stemmer = PorterStemmer()
                return [fallback_stemmer.stem(tok) for tok in tokens]
        if self._stemmer is not None:
            return [self._stemmer.stem(tok) for tok in tokens]
        return tokens

    def preprocess(self, text: str) -> str:
        """Run the full preprocessing pipeline and return cleaned text."""
        if not isinstance(text, str):
            raise ValueError("Input text must be a string.")
        if not text.strip():
            return ""

        lowered = self.to_lowercase(text)
        no_punct = self.remove_punctuation_and_special_chars(lowered)
        tokens = self.tokenize(no_punct)
        filtered = self.remove_stop_words(tokens)
        normalized = self.normalize_tokens(filtered)
        return " ".join(normalized)

    def preprocess_with_details(self, text: str) -> dict[str, Any]:
        """Run preprocessing and return intermediate steps for UI display."""
        if not isinstance(text, str):
            raise ValueError("Input text must be a string.")
        if not text.strip():
            return {
                "original": text,
                "lowercased": "",
                "no_punctuation": "",
                "tokens": [],
                "filtered_tokens": [],
                "normalized_tokens": [],
                "cleaned_text": "",
            }

        lowered = self.to_lowercase(text)
        no_punct = self.remove_punctuation_and_special_chars(lowered)
        tokens = self.tokenize(no_punct)
        filtered = self.remove_stop_words(tokens)
        normalized = self.normalize_tokens(filtered)

        return {
            "original": text,
            "lowercased": lowered,
            "no_punctuation": no_punct,
            "tokens": tokens,
            "filtered_tokens": filtered,
            "normalized_tokens": normalized,
            "cleaned_text": " ".join(normalized),
        }


# Default module-level preprocessor instance for convenience
_default_preprocessor: TextPreprocessor | None = None


def get_default_preprocessor() -> TextPreprocessor:
    """Return a cached default TextPreprocessor instance."""
    global _default_preprocessor
    if _default_preprocessor is None:
        _default_preprocessor = TextPreprocessor()
    return _default_preprocessor


def preprocess_text(
    text: str,
    use_lemmatization: bool = True,
    use_stemming: bool = False,
) -> str:
    """Convenience wrapper to preprocess a single string."""
    if use_lemmatization and not use_stemming:
        return get_default_preprocessor().preprocess(text)
    return TextPreprocessor(
        use_lemmatization=use_lemmatization,
        use_stemming=use_stemming,
    ).preprocess(text)


def validate_input_text(text: Any) -> str:
    """
    Validate raw user input text before prediction.

    Raises:
        ValueError: If text is None, not a string, empty, whitespace-only,
                    or contains no meaningful words after preprocessing.
    Returns:
        The cleaned text string if valid.
    """
    if text is None or not isinstance(text, str):
        raise ValueError("Invalid input: text must be a non-empty string.")

    stripped = text.strip()
    if not stripped:
        raise ValueError("Input text cannot be empty or whitespace only.")

    # Check if text contains only punctuation/symbols/digits
    if all(ch in string.punctuation or ch.isspace() or ch.isdigit() for ch in stripped):
        raise ValueError(
            "Input text contains only punctuation, special characters, or numbers. "
            "Please enter a news headline or article."
        )

    cleaned = preprocess_text(stripped)
    if not cleaned:
        raise ValueError(
            "No meaningful words remained after NLP preprocessing (stop words / "
            "short tokens removed). Please provide a longer news headline or article."
        )

    return cleaned
