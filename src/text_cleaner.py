"""Utilities for normalizing and cleaning extracted document text."""

import re

# Matches the 5-line attribution header prepended to collected .txt files in Phase 1
_TXT_HEADER_PATTERN = re.compile(
    r"^Title:\s*.*\nSource:\s*.*\nURL:\s*.*\nLicense:\s*.*\n-{10,}\n*",
    flags=re.MULTILINE,
)

# Matches control characters except newline (\n) and tab (\t)
_CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_attribution_header(text: str) -> str:
    """Remove the Phase 1 attribution header block from a TXT document if present.

    Metadata fields (title, source, URL, license) are preserved separately in
    metadata records, so removing the repeated header keeps downstream chunks
    focused on educational content.
    """
    return _TXT_HEADER_PATTERN.sub("", text, count=1)


def clean_text(raw_text: str | None, strip_header: bool = False) -> str:
    """Normalize line endings, remove control artifacts, and tidy whitespace.

    Args:
        raw_text: Extracted text string (or None).
        strip_header: Whether to strip the Phase 1 TXT attribution header block.

    Returns:
        Cleaned plain-text string ready for downstream chunking.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = _CONTROL_CHARS_PATTERN.sub("", text)

    if strip_header:
        text = strip_attribution_header(text)

    # Normalize horizontal whitespace line-by-line while keeping paragraph structure
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(cleaned_lines)

    # Collapse 3 or more consecutive newlines into a single blank line separator
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
