"""Medical text normalizer and cleaner for clinical and consumer health documents.

Applies deterministic whitespace normalization, XML/HTML stripping,
and stable ID generation while preserving clinical terminology, drug names,
and symptom descriptions exactly as stated.
"""

import hashlib
import html
import re
from typing import Literal

# Regex patterns for HTML/XML tag removal and whitespace normalization
_HTML_TAG_REGEX = re.compile(r"<[^>]+>")
_MULTIPLE_NEWLINES_REGEX = re.compile(r"\n{3,}")
_MULTIPLE_SPACES_REGEX = re.compile(r"[ \t]+")
_TRAILING_PUNCTUATION_SPACE_REGEX = re.compile(r"\s+([,.:;?!])")


def clean_html_xml(text: str) -> str:
    """Unescape HTML entities and remove XML/HTML markup tags."""
    if not text:
        return ""
    # Unescape HTML/XML entities (&amp;, &lt;, etc.)
    unescaped = html.unescape(text)
    # Strip any markup tags
    stripped = _HTML_TAG_REGEX.sub("", unescaped)
    return stripped


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and consecutive whitespace while preserving paragraph breaks."""
    if not text:
        return ""
    # Standardize CRLF to LF
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple inline spaces and tabs
    normalized = _MULTIPLE_SPACES_REGEX.sub(" ", normalized)
    # Fix whitespace immediately preceding punctuation marks
    normalized = _TRAILING_PUNCTUATION_SPACE_REGEX.sub(r"\1", normalized)
    # Collapse 3 or more consecutive newlines down to 2 (paragraph break)
    normalized = _MULTIPLE_NEWLINES_REGEX.sub("\n\n", normalized)
    return normalized.strip()


def generate_deterministic_id(
    domain: Literal["medical", "biomedical"],
    entity_type: Literal["doc", "qa"],
    dataset_name: str,
    unique_key: str,
) -> str:
    """Generate deterministic, collision-resistant record ID using SHA-256.

    Args:
        domain: 'medical' or 'biomedical'
        entity_type: 'doc' or 'qa'
        dataset_name: Ingestion dataset (e.g. 'medquad', 'bioasq')
        unique_key: Unique identifier string from source (e.g. file_id + qid)

    Returns:
        Formatted deterministic ID string, e.g. 'doc_med_medquad_a1b2c3d4e5f6'
    """
    clean_key = f"{domain}:{entity_type}:{dataset_name.lower()}:{unique_key.strip()}"
    digest = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16]
    domain_short = "med" if domain == "medical" else "bio"
    return f"{entity_type}_{domain_short}_{dataset_name.lower()[:7]}_{digest}"


class MedicalNormalizer:
    """Medical domain text cleaning and record normalization."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Apply full cleaning pipeline: HTML/XML stripping and whitespace normalization."""
        if not raw_text:
            return ""
        stripped = clean_html_xml(raw_text)
        return normalize_whitespace(stripped)

    @staticmethod
    def normalize_question_type(qtype: str | None) -> str:
        """Normalize MedQuAD question types into clean canonical lowercase labels."""
        if not qtype:
            return "general"
        cleaned = qtype.strip().lower()
        # Standardize common MedQuAD question type formats
        cleaned = re.sub(r"[\s_-]+", "_", cleaned)
        return cleaned

    @staticmethod
    def is_answer_removed_or_empty(answer_text: str | None) -> bool:
        """Detect whether a MedQuAD answer was intentionally removed or left blank.

        MedQuAD contains records where answers were removed from MedlinePlus subsets
        due to copyright restrictions. These records must NOT be reconstructed.
        """
        if not answer_text or not answer_text.strip():
            return True

        cleaned_lower = answer_text.strip().lower()
        removal_markers = [
            "answer removed due to copyright",
            "due to copyright restrictions",
            "content has been removed",
            "intentionally removed",
            "copyright restriction",
            "no answer provided",
        ]
        return any(marker in cleaned_lower for marker in removal_markers)
