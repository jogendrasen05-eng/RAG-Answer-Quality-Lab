"""Unit tests for src/text_cleaner.py."""

from src.text_cleaner import clean_text, strip_attribution_header


def test_clean_text_handles_empty_and_none() -> None:
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("   \n\t\r\n  ") == ""


def test_clean_text_normalizes_whitespace_and_newlines() -> None:
    raw = "Line   one\t\twith   spaces\r\n\r\n\r\n\r\nLine two\u00a0here\x00"
    cleaned = clean_text(raw)
    assert cleaned == "Line one with spaces\n\nLine two here"


def test_strip_attribution_header_removes_phase1_header_only() -> None:
    sample = (
        "Title: What is Machine Learning?\n"
        "Source: Google Machine Learning Education (Intro to ML)\n"
        "URL: https://developers.google.com/machine-learning/intro-to-ml/what-is-ml\n"
        "License: Creative Commons Attribution 4.0 (CC BY 4.0)\n"
        "------------------------------------------------------------\n"
        "Machine learning trains models from data."
    )
    assert strip_attribution_header(sample) == "Machine learning trains models from data."
    assert clean_text(sample, strip_header=True) == "Machine learning trains models from data."


def test_strip_attribution_header_leaves_regular_text_untouched() -> None:
    regular = "Supervised learning uses labeled examples."
    assert strip_attribution_header(regular) == regular
