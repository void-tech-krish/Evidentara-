"""Comparative Medical Query Decomposition and Balanced Evidence Retrieval.

Addresses evidence starvation in comparative medical inquiries (e.g., 'What is the
difference between heart failure and cardiac arrest?').

When a query asks to compare, differentiate, or distinguish between two clinical conditions
or pharmacological agents:
1. Decomposes the comparative inquiry into sub-queries targeting both entities.
2. Filters non-substantive link/stub chunks that lack clinical content.
3. Retrieves and pools candidate passages from both entity branches and the comparative relation.
4. Reranks candidates and applies balanced evidence selection to guarantee representation for both entities.
"""

from __future__ import annotations

import re
from typing import Any

# Comparative query patterns
_COMPARATIVE_PATTERNS = [
    re.compile(
        r"(?:what\s+(?:is|are)\s+the\s+)?(?:differences?|distinctions?)\s+between\s+(?P<e1>.+?)\s+(?:and|versus|vs\.?)\s+(?P<e2>[^?.,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:compare|comparison\s+between)\s+(?P<e1>.+?)\s+(?:and|versus|vs\.?)\s+(?P<e2>[^?.,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"differentiate\s+(?:between\s+)?(?P<e1>.+?)\s+(?:and|from)\s+(?P<e2>[^?.,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"how\s+does\s+(?P<e1>.+?)\s+differ\s+from\s+(?P<e2>[^?.,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<e1>[a-zA-Z0-9\s\-]+?)\s+(?:versus|vs\.?)\s+(?P<e2>[a-zA-Z0-9\s\-]+?)(?:\?|$)",
        re.IGNORECASE,
    ),
]


def is_stub_link_chunk(text: str) -> bool:
    """Detect whether a passage is a referral URL/PDQ/echo stub without substantive clinical content."""
    from app.ingestion.corpus_quality import is_url_or_crossref_stub

    return is_url_or_crossref_stub(text)


def decompose_comparative_query(query: str) -> tuple[bool, str | None, str | None, list[str]]:
    """Detect and decompose a comparative medical query into entity sub-queries.

    Args:
        query: Raw user query string.

    Returns:
        tuple: (is_comparative, entity1, entity2, list_of_sub_queries)
    """
    clean_q = query.strip()
    for pattern in _COMPARATIVE_PATTERNS:
        match = pattern.search(clean_q)
        if match:
            e1 = match.group("e1").strip().rstrip("?.,")
            e2 = match.group("e2").strip().rstrip("?.,")
            # Filter out trivially short tokens or questions
            if len(e1) < 2 or len(e2) < 2:
                continue
            sub_queries = [
                clean_q,
                f"{e1} definition symptoms causes clinical characteristics",
                f"{e2} definition symptoms causes clinical characteristics",
                f"{e1} versus {e2} clinical differences distinctions",
            ]
            return True, e1, e2, sub_queries

    return False, None, None, []


def balanced_comparative_selection(
    reranked_candidates: list[dict[str, Any]],
    e1: str,
    e2: str,
    top_k: int = 5,
    e1_scores: dict[str, float] | None = None,
    e2_scores: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Select top reranked evidence ensuring balanced representation for both comparative entities.

    Guarantees:
    - If candidates exist for Entity 1, up to 2 top candidates are selected (sorted by entity-specific
      relevance if `e1_scores` is provided, otherwise comparative reranker order).
    - If candidates exist for Entity 2, up to 2 top candidates are selected (sorted by entity-specific
      relevance if `e2_scores` is provided, otherwise comparative reranker order).
    - Remaining slots up to top_k are filled by the next-highest scoring candidates.
    - Non-substantive stubs are excluded.
    """
    if not reranked_candidates:
        return []

    from app.retrieval.query_understanding import expand_medical_query_terms

    e1_expanded, _ = expand_medical_query_terms(e1)
    e2_expanded, _ = expand_medical_query_terms(e2)

    # Clean word sets for entity matching (including clinical/biomedical synonym & abbreviation expansions)
    e1_words = {w for w in re.findall(r"[a-z0-9]+", e1.lower()) if len(w) > 2}
    e2_words = {w for w in re.findall(r"[a-z0-9]+", e2.lower()) if len(w) > 2}
    e1_alt_phrases = [p.strip().lower() for p in re.findall(r"[a-z0-9][a-z0-9\-\s]{2,}", e1_expanded) if p.strip().lower() != e1.lower()]
    e2_alt_phrases = [p.strip().lower() for p in re.findall(r"[a-z0-9][a-z0-9\-\s]{2,}", e2_expanded) if p.strip().lower() != e2.lower()]

    def _matches_entity(cand: dict[str, Any], e_words: set[str], alt_phrases: list[str]) -> bool:
        content = (str(cand.get("title", "")) + " " + str(cand.get("snippet", ""))).lower()
        for phrase in alt_phrases:
            if phrase and phrase in content:
                return True
        if not e_words:
            return False
        # Entity matches if at least 50% of words (or all if <=2 words) appear
        match_count = sum(1 for w in e_words if w in content)
        threshold = len(e_words) if len(e_words) <= 2 else int(len(e_words) * 0.5)
        return match_count >= threshold

    substantive = [c for c in reranked_candidates if not is_stub_link_chunk(str(c.get("snippet", "")))]
    if not substantive:
        substantive = reranked_candidates

    e1_candidates = [c for c in substantive if _matches_entity(c, e1_words, e1_alt_phrases)]
    e2_candidates = [c for c in substantive if _matches_entity(c, e2_words, e2_alt_phrases)]

    def _cand_key(cand: dict[str, Any]) -> str:
        return str(cand.get("chunk_id") or cand.get("source_id") or id(cand))

    if e1_scores:
        e1_candidates = sorted(
            e1_candidates,
            key=lambda c: e1_scores.get(_cand_key(c), float(c.get("reranker_score") or -999.0)),
            reverse=True,
        )
    if e2_scores:
        e2_candidates = sorted(
            e2_candidates,
            key=lambda c: e2_scores.get(_cand_key(c), float(c.get("reranker_score") or -999.0)),
            reverse=True,
        )

    selected: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    def _add_cand(cand: dict[str, Any]) -> None:
        cid = _cand_key(cand)
        if cid not in chosen_ids and len(selected) < top_k:
            chosen_ids.add(cid)
            selected.append(cand)

    # 1. Pick top for e1 (up to 2)
    for c in e1_candidates[:2]:
        _add_cand(c)

    # 2. Pick top for e2 (up to 2)
    for c in e2_candidates[:2]:
        _add_cand(c)

    # 3. Fill remaining slots up to top_k from highest reranked substantive candidates
    for c in substantive:
        _add_cand(c)

    return selected
