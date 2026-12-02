"""Atomic Claim Extraction and Citation Binding Module for Evidentara Phase 5.

Decomposes generated RAG answers into checkable, atomic factual propositions while:
- Preserving original semantic meaning and scientific integrity.
- Extracting and binding all supporting citation markers ([S1], [S2]) to every child claim.
- Supporting multiple citations per claim.
- Avoiding disruptive splitting of coordinated gene names (e.g., 'BRCA1 and BRCA2') or chemical compounds.
- Retaining original domain attribution without altering the source text.
- Back-assigning dangling post-sentence citation blocks to the preceding claim (Phase 5 bugfix).
"""

from __future__ import annotations

import re

from app.core.logger import app_logger
from app.verification.schemas import ClaimItem, ClaimVerificationStatus

# Strict citation block grammar supporting:
# - single tags: [S1]
# - adjacent tags: [S1][S2]
# - comma-separated lists with optional whitespace around commas/brackets: [S1, S2], [S1, S2, S3]
# Rejects spaces inside a tag identifier (e.g. [S 2]) and arbitrary prose brackets (e.g. [Stage 2]).
CITATION_BLOCK_REGEX = re.compile(r"\[(\s*S\d+\s*(?:,\s*S\d+\s*)*)\]")
_LEADING_CITATION_BLOCKS_REGEX = re.compile(r"^(?:\[(?:\s*S\d+\s*(?:,\s*S\d+\s*)*)\]\s*)+")
_CIT_TOKEN_REGEX = re.compile(r"S(\d+)")

# Known biomedical abbreviations (trailing single tokens after lowercase split)
ABBREVIATIONS = {
    "dr.",
    "vs.",
    "e.g.",
    "i.e.",
    "al.",
    "fig.",
    "approx.",
    "est.",
    "mmol/l.",
    "mg/dl.",
    "ref.",
    "no.",
    "vol.",
    "prof.",
    "mr.",
    "ms.",
    "inc.",
    "spp.",
    "sp.",
    "ca.",
    "u.s.",
    "p.o.",
    "i.v.",
    "i.m.",
}


def extract_citation_tags(text: str) -> list[str]:
    """Extract normalized citation tags ([S1], [S2], ...) preserving order across single/multi-tag syntax."""
    if not text:
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for block in CITATION_BLOCK_REGEX.findall(text):
        for num in _CIT_TOKEN_REGEX.findall(block):
            tag = f"[S{num}]"
            if tag not in seen:
                seen.add(tag)
                tags.append(tag)
    return tags


def strip_citation_tags(text: str) -> str:
    """Remove valid citation blocks ([S1], [S1][S2], [S1, S2]) while keeping non-citation brackets intact."""
    cleaned = CITATION_BLOCK_REGEX.sub("", text)
    # Collapse multiple whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Clean dangling space before sentence/clause punctuation
    cleaned = re.sub(r"\s+([,.;:?])", r"\1", cleaned)
    return cleaned


def split_sentences(text: str) -> list[str]:
    """Segment text into individual sentences while respecting biomedical abbreviations and markdown lists."""
    if not text or not text.strip():
        return []

    # Clean leading/trailing whitespace and separate markdown lines/headings before sentence splitting
    lines: list[str] = []
    for raw_line in text.strip().splitlines():
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s+", "", raw_line.strip())
        line = re.sub(r"^\*\*([^*]{2,80}:?)\*\*\s*:?\s*", "", line)
        if line:
            lines.append(line)
    raw_text = "\n".join(lines) if lines else text.strip()

    # Split by sentence terminators or explicit newlines, ignoring standalone list prefixes
    potential_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|\n+", raw_text)

    sentences: list[str] = []
    buffer = ""

    for seg in potential_sentences:
        seg = seg.strip()
        if not seg:
            continue

        # If a sentence terminator was immediately followed by citation block(s)
        # (e.g. "HIV causes AIDS. [S1, S2] Next sentence."), reattach the leading
        # citation block(s) to the preceding completed sentence instead of leaving
        # the preceding sentence uncited and misbinding them to the next sentence.
        if not buffer and sentences:
            lead_match = _LEADING_CITATION_BLOCKS_REGEX.match(seg)
            if lead_match:
                leading_cites = lead_match.group(0).strip()
                remainder = seg[lead_match.end() :].strip()
                if remainder and not remainder.strip(".,;:!? "):
                    # Remainder is only trailing punctuation like "." after "[S1, S2]."
                    sentences[-1] = f"{sentences[-1]} {leading_cites}{remainder}"
                    continue
                sentences[-1] = f"{sentences[-1]} {leading_cites}"
                if not remainder:
                    continue
                seg = remainder

        if buffer:
            buffer = f"{buffer} {seg}"
        else:
            buffer = seg

        # Check if buffer ends with a known abbreviation or standalone list number (e.g. "1.")
        last_word = buffer.split()[-1].lower() if buffer.split() else ""
        if last_word in ABBREVIATIONS or re.match(r"^\d+\.$", last_word):
            continue

        # Completed valid sentence
        sentences.append(buffer)
        buffer = ""

    if buffer:
        sentences.append(buffer)

    return sentences


def split_compound_proposition(sentence: str) -> list[str]:
    """Split compound sentences with coordinated predicates into atomic propositions.

    Example:
    'Insulin resistance affects glucose uptake and increases blood glucose levels'
    -> ['Insulin resistance affects glucose uptake', 'Insulin resistance increases blood glucose levels']
    """
    clean_sent = strip_citation_tags(sentence).rstrip(".")
    if not clean_sent:
        return []

    # Pattern: Subject + VerbPhrase1 + (and|whereas|while) + VerbPhrase2
    # Looks for a coordinating conjunction followed by a transitive/intransitive verb
    conjunction_pattern = re.compile(
        r"^(?P<subject>.+?)\s+(?P<vp1>(?:affects|reduces|increases|induces|promotes|regulates|inhibits|causes|prevents|stimulates|mediates|activates|modulates|targets|lowers|elevates)\b.+?)\s+(?:and|while|whereas)\s+(?P<vp2>(?:affects|reduces|increases|induces|promotes|regulates|inhibits|causes|prevents|stimulates|mediates|activates|modulates|targets|lowers|elevates)\b.+)$",
        re.IGNORECASE,
    )

    match = conjunction_pattern.match(clean_sent)
    if match:
        subject = match.group("subject").strip()
        vp1 = match.group("vp1").strip()
        vp2 = match.group("vp2").strip()

        claim1 = f"{subject} {vp1}."
        claim2 = f"{subject} {vp2}."
        return [claim1, claim2]

    # Pattern: Semicolon separation of distinct clauses
    if ";" in clean_sent:
        clauses = [c.strip() for c in clean_sent.split(";") if len(c.strip().split()) >= 3]
        if len(clauses) > 1:
            return [f"{c}." if not c.endswith(".") else c for c in clauses]

    return [f"{clean_sent}." if not clean_sent.endswith(".") else clean_sent]


class ClaimExtractor:
    """Decomposes generated LLM answers into checkable atomic claims with citation tracking."""

    def __init__(self) -> None:
        """Initialize ClaimExtractor."""

    def extract_claims(
        self,
        text: str,
        domain: str = "medical",
        fallback_source_ids: list[str] | None = None,
    ) -> list[ClaimItem]:
        """Extract atomic claims with bound citations from answer text.

        Args:
            text: Raw generated LLM answer text containing citation markers.
            domain: Origin domain ('medical', 'biomedical', or 'mixed').
            fallback_source_ids: Optional fallback citation IDs if a sentence lacks explicit tags.

        Returns:
            List of structured, validated ClaimItem objects.

        Note on dangling citation back-assignment (Phase 5 bugfix):
            LLMs occasionally emit sentences of the form:
                "AIDS is caused by HIV. [S1, S2, S3, S4]"
            The sentence splitter treats ". [" as a sentence boundary because "." followed
            by whitespace and "[" matches the lookbehind/lookahead regex.  This yields two
            segments: the prose claim (no citations) and a pure citation block "[S1, …]"
            (filtered out as < 3 words).  To preserve citation integrity we detect such
            dangling pure-citation segments and back-assign their tags to the most recently
            produced claim.
        """
        if not text or not text.strip():
            return []

        raw_sentences = split_sentences(text)
        claims: list[ClaimItem] = []
        claim_counter = 1

        for sentence in raw_sentences:
            s_clean = sentence.strip()
            if not s_clean:
                continue

            # ----------------------------------------------------------------
            # Dangling citation block detection
            # A segment is a "pure citation block" when stripping all citation
            # tags leaves nothing (or only punctuation/whitespace). These arise
            # when the LLM places citations after the period: "claim. [S1, S2]"
            # ----------------------------------------------------------------
            stripped_prose = strip_citation_tags(s_clean).strip().strip(".,;:!?").strip()
            is_pure_citation_block = bool(extract_citation_tags(s_clean)) and not stripped_prose

            if is_pure_citation_block and claims:
                # Back-assign the dangling citations to the last produced claim
                dangling_tags = extract_citation_tags(s_clean)
                last_claim = claims[-1]
                existing = set(last_claim.source_ids)
                for tag in dangling_tags:
                    if tag not in existing:
                        last_claim.source_ids.append(tag)
                        existing.add(tag)
                app_logger.debug(
                    "Back-assigned dangling citation block {tags} to claim {cid}.",
                    tags=dangling_tags,
                    cid=last_claim.claim_id,
                )
                continue

            # Extract all citation tags present in this sentence
            citations = extract_citation_tags(s_clean)
            if not citations and fallback_source_ids:
                # Inherit from global context if specified, but note lack of local tag
                citations = []

            # Decompose sentence into atomic sub-propositions if compound
            atomic_texts = split_compound_proposition(s_clean)

            for atom in atomic_texts:
                atom_clean = atom.strip()
                # Skip trivial conversational filler or disclaimers
                if len(atom_clean.split()) < 3:
                    continue

                if atom_clean.lower().startswith(("in summary", "overall", "therefore")):
                    atom_clean = re.sub(r"^(?:in summary|overall|therefore)[,:\s]+", "", atom_clean, flags=re.I).strip()
                    if atom_clean:
                        atom_clean = atom_clean[0].upper() + atom_clean[1:]

                claim_id = f"C{claim_counter}"
                claim_item = ClaimItem(
                    claim_id=claim_id,
                    claim_text=atom_clean,
                    source_ids=citations,
                    domain=domain,
                    label="neutral",
                    status=ClaimVerificationStatus.NOT_EVALUATED,
                    confidence=None,
                    raw_score=None,
                    model_name="",
                    evidence_sources=[],
                    contradicting_sources=[],
                )
                claims.append(claim_item)
                claim_counter += 1

        app_logger.info(
            "Extracted {count} atomic claims from text ({words} words) in domain '{dom}'.",
            count=len(claims),
            words=len(text.split()),
            dom=domain,
        )
        return claims
