"""Biomedical text normalizer and cleaner for literature abstracts and scientific QA.

Preserves scientific nomenclature, gene symbols (e.g. TP53, BRCA1), chemical formulas,
Greek letters (alpha, beta, gamma), and biological pathway terms without mutation.
"""

import re
from typing import Any

from app.ingestion.normalization.medical_normalizer import (
    clean_html_xml,
    normalize_whitespace,
)


class BiomedicalNormalizer:
    """Biomedical domain text cleaning and scientific record normalization."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Apply safe scientific text cleaning without altering molecular/gene notation."""
        if not raw_text:
            return ""
        stripped = clean_html_xml(raw_text)
        return normalize_whitespace(stripped)

    @staticmethod
    def normalize_question_type(qtype: str | None) -> str:
        """Normalize BioASQ question types (yesno, factoid, summary, list)."""
        if not qtype:
            return "summary"
        cleaned = qtype.strip().lower()
        if cleaned in {"yesno", "yes/no", "boolean"}:
            return "yesno"
        if cleaned in {"factoid", "entity"}:
            return "factoid"
        if cleaned in {"list", "enumeration"}:
            return "list"
        if cleaned in {"summary", "free_text", "descriptive"}:
            return "summary"
        return cleaned

    @staticmethod
    def normalize_exact_answer(exact_answer: Any) -> Any:
        """Normalize BioASQ exact answers (handling strings, lists of lists, or booleans)."""
        if exact_answer is None:
            return None
        if isinstance(exact_answer, str):
            cleaned = exact_answer.strip()
            if cleaned.lower() in {"yes", "no"}:
                return cleaned.lower()
            return cleaned
        if isinstance(exact_answer, list):
            # Flatten or clean list elements
            flattened: list[str] = []
            for item in exact_answer:
                if isinstance(item, list):
                    flattened.extend(str(sub).strip() for sub in item if str(sub).strip())
                elif str(item).strip():
                    flattened.append(str(item).strip())
            return flattened if len(flattened) > 1 else (flattened[0] if flattened else None)
        return str(exact_answer)

    @staticmethod
    def clean_pmid(pmid_or_url: str | None) -> str | None:
        """Extract clean numeric PMID from either a raw string or PubMed URL."""
        if not pmid_or_url:
            return None
        match = re.search(r"(\d{4,10})", str(pmid_or_url))
        return match.group(1) if match else None
