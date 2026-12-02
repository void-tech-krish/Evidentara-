"""Corpus Quality Auditing, Provenance Validation, and Derived Cleaning Utilities (Step 1).

Audits Medical (MedQuAD/NIH) and Biomedical (BioASQ/PubMed) document and chunk corpora
across 15 explicit integrity dimensions without overwriting raw source datasets:
1. Empty document detection
2. Duplicate content detection
3. Duplicate source/record ID detection
4. Missing titles
5. Missing or invalid source URLs
6. Broken, question-echo, or incomplete evidence records
7. Copyright and licensing metadata
8. Malformed markup/encoding or medical terminology artifacts
9. Missing PMIDs (biomedical)
10. Missing parent-document identifiers (chunks)
11. Duplicate passages (documents & boilerplate chunks)
12. URL-only / cross-reference referral stubs
13. Incomplete abstracts or truncated text
14. Incorrect domain assignments
15. Missing section metadata
"""

from __future__ import annotations

import hashlib
import html
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_HTML_TAG_RE = re.compile(r"</?(?:p|br|div|span|ul|ol|li|b|i|em|strong|a|sub|sup)\b[^>]*>", re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# URL-only / external cross-reference referral stubs lacking clinical facts
_URL_REFERRAL_RE = re.compile(
    r"(?:more\s+detailed\s+information|for\s+more\s+information|additional\s+information|"
    r"information\s+about\s+this\s+topic|to\s+learn\s+more)[^.?!\n]{0,80}"
    r"(?:available\s+at|visit|see)\s*(?:https?://|www\.)\S+",
    re.IGNORECASE,
)
_PDQ_REFERRAL_RE = re.compile(
    r"^\s*see\s+the\s+(?:pdq\s+)?summary\s+about\s+.+?\s+for\s+(?:more\s+)?information\.?\s*$",
    re.IGNORECASE,
)
_NO_ABSTRACT_RE = re.compile(
    r"^\s*(?:no\s+abstract\s+available|abstract\s+not\s+available)\.?$",
    re.IGNORECASE,
)

# Known GARD/Orphanet trailing boilerplate sentences that appear identically across hundreds of chunks
_BOILERPLATE_CHUNK_PREFIXES = (
    "much of this information comes from orphanet, a european rare disease database.",
    "the frequency of a sign or symptom is usually listed as a rough estimate of the percentage",
    "the first number of the fraction is how many people had the symptom, and the second number",
    "if the information is available, the table below includes how often the symptom is seen in",
)


@dataclass
class AuditSummary:
    """Aggregated counts across all 15 corpus quality checks."""

    total_records: int = 0
    empty_documents: int = 0
    duplicate_content_rows: int = 0
    duplicate_source_ids: int = 0
    missing_titles: int = 0
    missing_or_invalid_urls: int = 0
    broken_or_question_echo_records: int = 0
    missing_or_restricted_license: int = 0
    malformed_text_or_markup: int = 0
    missing_pmids: int = 0
    missing_parent_doc_ids: int = 0
    duplicate_passages: int = 0
    url_only_referral_stubs: int = 0
    incomplete_abstracts: int = 0
    incorrect_domain_assignments: int = 0
    missing_section_info: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "total_records": self.total_records,
            "empty_documents": self.empty_documents,
            "duplicate_content_rows": self.duplicate_content_rows,
            "duplicate_source_ids": self.duplicate_source_ids,
            "missing_titles": self.missing_titles,
            "missing_or_invalid_urls": self.missing_or_invalid_urls,
            "broken_or_question_echo_records": self.broken_or_question_echo_records,
            "missing_or_restricted_license": self.missing_or_restricted_license,
            "malformed_text_or_markup": self.malformed_text_or_markup,
            "missing_pmids": self.missing_pmids,
            "missing_parent_doc_ids": self.missing_parent_doc_id if hasattr(self, "missing_parent_doc_id") else self.missing_parent_doc_ids,
            "duplicate_passages": self.duplicate_passages,
            "url_only_referral_stubs": self.url_only_referral_stubs,
            "incomplete_abstracts": self.incomplete_abstracts,
            "incorrect_domain_assignments": self.incorrect_domain_assignments,
            "missing_section_info": self.missing_section_info,
        }
        if self.extra:
            d["extra"] = dict(self.extra)
        return d


def normalize_for_dedup(text: str) -> str:
    """Normalize text solely for exact-content deduplication checks."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def content_sha256(text: str) -> str:
    """Compute SHA-256 over whitespace-normalized lowercased text."""
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def clean_markup_and_whitespace(text: str) -> str:
    """Safely normalize HTML entities/tags and control characters while preserving clinical meaning."""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    cleaned = cleaned.replace("\ufffd", "").replace("\xa0", " ")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def is_question_echo_record(title: str, text: str) -> bool:
    """Detect MedQuAD records whose answer merely echoes the question without clinical facts."""
    clean_text = re.sub(r"\s+", " ", text.strip().lower()).rstrip("?.! ")
    if not clean_text or len(clean_text.split()) > 20:
        return False

    # Extract question segment after 'Focus: Question'
    q_part = title.split(":", 1)[1].strip() if ":" in title else title.strip()
    clean_q = re.sub(r"\s+", " ", q_part.lower()).rstrip("?.! ")
    if clean_text == clean_q and text.strip().endswith("?"):
        return True
    if text.strip().endswith("?") and len(clean_text.split()) <= 12 and (
        clean_text.startswith(("what are", "what causes", "how might", "how is", "how to"))
    ):
        return True
    return False


def is_url_or_crossref_stub(text: str) -> bool:
    """Detect URL-only referral stubs (http/https/www) or zero-content cross-reference stubs."""
    clean = text.strip()
    words = clean.split()
    if _PDQ_REFERRAL_RE.match(clean):
        return True
    if len(words) < 25 and (
        "http://" in clean
        or "https://" in clean
        or "www." in clean.lower()
        or bool(_URL_REFERRAL_RE.search(clean))
    ):
        return True
    if len(words) < 40 and _URL_REFERRAL_RE.search(clean):
        # Also catch records consisting solely of agency address + phone + URL
        non_url_tokens = [w for w in words if not any(x in w.lower() for x in ("http", "www.", "@"))]
        if len(non_url_tokens) <= 18 and ("nih" in clean.lower() or "available at" in clean.lower()):
            return True
    return False


def is_incomplete_abstract_text(text: str, domain: str) -> bool:
    """Check whether biomedical abstract/text is an empty placeholder or mid-sentence truncation stub."""
    clean = text.strip()
    if not clean or _NO_ABSTRACT_RE.match(clean):
        return True
    if domain == "biomedical" and len(clean.split()) < 15 and clean.endswith("..."):
        return True
    return False


def infer_section_metadata(doc: dict[str, Any], domain: str) -> str:
    """Derive human-auditable section metadata from existing MedQuAD/BioASQ/PubMed metadata."""
    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    explicit = str(meta.get("section") or doc.get("section") or "").strip()
    if explicit:
        return explicit

    if domain == "medical":
        qtype = str(meta.get("question_type") or meta.get("qtype") or "").strip()
        if qtype:
            return qtype
        title = str(doc.get("title") or "").lower()
        if any(k in title for k in ("what is", "what are", "definition")):
            return "information"
        if "symptom" in title:
            return "symptoms"
        if any(k in title for k in ("cause", "genetic", "inherited")):
            return "causes"
        if any(k in title for k in ("treat", "therap", "manage")):
            return "treatment"
        if any(k in title for k in ("diagnos", "test", "exam", "screen")):
            return "diagnosis"
        if any(k in title for k in ("prevent", "risk")):
            return "prevention_and_risk"
        if any(k in title for k in ("research", "trial", "outlook", "prognosis")):
            return "research_and_prognosis"
        subfolder = str(meta.get("subfolder") or "").strip()
        return subfolder or "general_clinical"

    # Biomedical
    ds = str(doc.get("source_dataset") or "")
    if ds == "BioASQ-14b":
        return "bioasq_evidence_snippet"
    if ds == "PubMed-NCBI":
        return "pubmed_abstract"
    return "biomedical_literature"


def make_collision_free_record_id(doc: dict[str, Any], domain: str, used_ids: set[str]) -> tuple[str, bool]:
    """Ensure unique record_id without silently dropping distinct clinical documents."""
    orig_id = str(doc.get("record_id") or "").strip()
    if orig_id and orig_id not in used_ids:
        used_ids.add(orig_id)
        return orig_id, False

    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    seed = "|".join([
        domain,
        str(doc.get("source_url") or ""),
        str(doc.get("title") or ""),
        str(meta.get("subfolder") or ""),
        str(meta.get("medquad_qid") or ""),
        content_sha256(str(doc.get("text") or ""))[:16],
    ])
    prefix = "doc_med_medquad_" if domain == "medical" else "doc_bio_"
    candidate = f"{prefix}{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"
    suffix = 1
    while candidate in used_ids:
        candidate = f"{prefix}{hashlib.sha256(f'{seed}:{suffix}'.encode()).hexdigest()[:16]}"
        suffix += 1
    used_ids.add(candidate)
    return candidate, bool(orig_id)


def compute_document_quality(
    doc: dict[str, Any],
    expected_domain: str,
    *,
    is_duplicate_content: bool = False,
    is_duplicate_id: bool = False,
) -> tuple[float, list[str]]:
    """Compute transparent, auditable quality score in [0.0, 1.0] and diagnostic flags."""
    score = 1.0
    flags: list[str] = []

    text = str(doc.get("text") or "").strip()
    title = str(doc.get("title") or "").strip()
    url = str(doc.get("source_url") or "").strip()
    lic = str(doc.get("license") or "").strip()
    dom = str(doc.get("domain") or "").strip().lower()
    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    pmid = str(doc.get("pmid") or meta.get("pmid") or "").strip()
    section = str(meta.get("section") or doc.get("section") or "").strip()

    if not text:
        flags.append("empty_document")
        return 0.0, flags

    if dom != expected_domain:
        flags.append("incorrect_domain_assignment")
        score -= 0.25

    if not title:
        flags.append("missing_title")
        score -= 0.15

    if not url or not url.startswith(("http://", "https://")):
        flags.append("missing_or_invalid_url")
        score -= 0.10

    if not lic or lic.lower() in {"unknown", "none"}:
        flags.append("missing_license")
        score -= 0.10

    if expected_domain == "biomedical" and not pmid:
        flags.append("missing_pmid")
        score -= 0.10

    if not section:
        flags.append("missing_section_info")
        score -= 0.05

    if _HTML_TAG_RE.search(text) or "\ufffd" in text or _CONTROL_CHAR_RE.search(text):
        flags.append("malformed_markup_or_encoding")
        score -= 0.05

    if is_duplicate_content:
        flags.append("duplicate_content")
        score -= 0.35

    if is_duplicate_id:
        flags.append("duplicate_source_id")
        score -= 0.10

    if is_url_or_crossref_stub(text):
        flags.append("url_only_referral_stub")
        score -= 0.70

    if is_question_echo_record(title, text):
        flags.append("broken_question_echo")
        score -= 0.75

    if is_incomplete_abstract_text(text, expected_domain):
        flags.append("incomplete_abstract")
        score -= 0.50

    return round(max(0.0, min(1.0, score)), 4), flags


def is_repetitive_boilerplate_chunk(content: str, duplicate_count: int) -> bool:
    """Identify repeated zero-disease-value boilerplate chunks (e.g., GARD Orphanet footer)."""
    if duplicate_count <= 3:
        return False
    low = content.strip().lower()
    return low.startswith(_BOILERPLATE_CHUNK_PREFIXES)


def count_chunk_content_frequencies(chunks: list[dict[str, Any]]) -> Counter[str]:
    """Return normalized content frequency map across chunk records."""
    counts: Counter[str] = Counter()
    for ch in chunks:
        txt = str(ch.get("content") or ch.get("text") or "").strip()
        if txt:
            counts[content_sha256(txt)] += 1
    return counts
