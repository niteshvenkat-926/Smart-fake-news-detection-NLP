"""Unit tests for NLP text preprocessing and input validation."""

import pytest

from src.preprocessing import TextPreprocessor, preprocess_text, validate_input_text


class TestTextPreprocessing:
    """Tests covering lowercase conversion, punctuation, stop words, and edge cases."""

    def test_lowercase_conversion(self):
        result = preprocess_text("BREAKING NEWS: FEDERAL RESERVE RATES")
        assert result == result.lower()
        assert "breaking" in result
        assert "federal" in result

    def test_punctuation_and_special_character_removal(self):
        text = "Shocking!! Wait... Is this @real #news? (100% $fake!) https://example.com <b>tag</b>"
        cleaned = preprocess_text(text)
        for char in ["!", "?", ".", "@", "#", "%", "$", "(", ")", "<", ">", "/"]:
            assert char not in cleaned
        assert "http" not in cleaned
        assert "example" not in cleaned

    def test_stop_word_removal(self):
        text = "The president and the senate were in a meeting about the budget"
        cleaned = preprocess_text(text)
        tokens = cleaned.split()
        for stop in ["the", "and", "were", "in", "about"]:
            assert stop not in tokens
        assert "president" in tokens
        assert "senate" in tokens
        assert "budget" in tokens

    def test_lemmatization_and_stemming_modes(self):
        text = "Economists reported rising markets and unexpected changes"
        lemmatized = preprocess_text(text, use_lemmatization=True, use_stemming=False)
        stemmed = preprocess_text(text, use_lemmatization=False, use_stemming=True)
        assert isinstance(lemmatized, str) and len(lemmatized) > 0
        assert isinstance(stemmed, str) and len(stemmed) > 0
        assert lemmatized != stemmed

    def test_mutually_exclusive_lemmatization_and_stemming(self):
        with pytest.raises(ValueError):
            TextPreprocessor(use_lemmatization=True, use_stemming=True)

    def test_empty_and_whitespace_handling_in_preprocess(self):
        assert preprocess_text("") == ""
        assert preprocess_text("   \t\n  ") == ""

    def test_special_characters_only_clean_to_empty(self):
        assert preprocess_text("!@#$%^&*()_+-=[]{}|;':\",./<>?") == ""

    def test_numeric_only_input_cleans_to_empty(self):
        assert preprocess_text("1234567890 2026 999") == ""

    def test_invalid_non_string_input_raises_value_error(self):
        with pytest.raises(ValueError):
            preprocess_text(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            preprocess_text(12345)  # type: ignore[arg-type]

    def test_preprocess_with_details_returns_all_stages(self):
        prep = TextPreprocessor()
        details = prep.preprocess_with_details("Breaking: Markets rally today!")
        assert set(details.keys()) == {
            "original",
            "lowercased",
            "no_punctuation",
            "tokens",
            "filtered_tokens",
            "normalized_tokens",
            "cleaned_text",
        }
        assert details["cleaned_text"] == " ".join(details["normalized_tokens"])


class TestInputValidation:
    """Tests for validate_input_text edge cases."""

    def test_validate_empty_input(self):
        with pytest.raises(ValueError, match="empty"):
            validate_input_text("")

    def test_validate_whitespace_only_input(self):
        with pytest.raises(ValueError, match="empty"):
            validate_input_text("   \n\t  ")

    def test_validate_special_characters_only(self):
        with pytest.raises(ValueError):
            validate_input_text("!!!@@@###$$$")

    def test_validate_numeric_only_input(self):
        with pytest.raises(ValueError):
            validate_input_text("9876543210")

    def test_validate_invalid_type_input(self):
        with pytest.raises(ValueError):
            validate_input_text(["headline"])
        with pytest.raises(ValueError):
            validate_input_text(None)

    def test_validate_very_short_meaningful_text(self):
        cleaned = validate_input_text("Election")
        assert cleaned == "election"
