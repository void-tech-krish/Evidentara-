"""Domain-Specific Evidence Selection and Context Budgeting Module for Evidentara Phase 4.

Filters, deduplicates, and organizes reranked evidence candidate passages
within token context constraints before LLM prompt assembly.

Guarantees:
- Strict preservation of source metadata (PMIDs, titles, URLs, licenses).
- Intelligent chunk deduplication to avoid repetitive excerpts.
- Preservation of diverse and scientifically contradictory findings.
- Token budget enforcement respecting active LLM context boundaries.
- Unambiguous domain provenance tagging for multi-domain inquiries.
"""

from __future__ import annotations

import re
from typing import Any

from app.core.logger import app_logger

DEFAULT_MAX_EVIDENCE = 5
DEFAULT_MAX_TOKENS = 1500
DEFAULT_MIXED_MAX_TOKENS = 2000


def estimate_token_count(text: str) -> int:
    """Fast estimation of token count using biomedical word heuristic (~1.3 tokens/word)."""
    if not text:
        return 0
    words = len(text.strip().split())
    return max(1, int(words * 1.3))


def _clean_word_set(text: str) -> set[str]:
    """Extract lowercased alphanumeric words for lexical overlap comparison."""
    tokens = re.findall(r"[a-z0-9\-]+", text.lower())
    return {t for t in tokens if len(t) > 2}


def is_near_duplicate(candidate_text: str, seen_texts: list[str], threshold: float = 0.85) -> bool:
    """Detect whether candidate_text is near-identical to an already selected passage.

    Uses Jaccard overlap on token sets. Legitimate scientific contradictions or varying
    conclusions generally have lower overlap than 0.85 and are preserved.
    """
    c_words = _clean_word_set(candidate_text)
    if not c_words:
        return False

    for seen in seen_texts:
        s_words = _clean_word_set(seen)
        if not s_words:
            continue
        intersection = len(c_words & s_words)
        union = len(c_words | s_words)
        similarity = intersection / union if union > 0 else 0.0
        if similarity >= threshold:
            return True

    return False


def select_evidence_for_domain(
    candidates: list[dict[str, Any]],
    domain: str,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Select and budget reranked evidence passages for a specific domain.

    Args:
        candidates: List of reranked candidate dictionaries sorted by reranker_score.
        domain: Expected domain ('medical' or 'biomedical').
        max_evidence: Maximum number of passages to select.
        max_tokens: Token budget for the selected evidence corpus.

    Returns:
        List of selected, deduplicated evidence candidate dicts.
    """
    if not candidates:
        return []

    selected: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    seen_snippets: list[str] = []
    current_token_count = 0

    for item in candidates:
        if len(selected) >= max_evidence:
            break

        # Check domain isolation
        item_domain = str(item.get("domain") or "").lower().strip()
        if item_domain and item_domain != domain:
            app_logger.warning(
                "Skipping cross-domain candidate in {target} selector: chunk={cid} (domain={dom})",
                target=domain,
                cid=item.get("chunk_id"),
                dom=item_domain,
            )
            continue

        chunk_id = str(item.get("chunk_id") or "")
        if chunk_id and chunk_id in seen_chunk_ids:
            continue

        snippet = str(item.get("snippet") or item.get("text") or "").strip()
        title = str(item.get("title") or "").strip()
        full_content = f"{title}\n{snippet}".strip() if title else snippet

        # Check for near-identical duplicate passages from the same or related documents
        if is_near_duplicate(full_content, seen_snippets, threshold=0.85):
            continue

        passage_tokens = estimate_token_count(full_content)
        if current_token_count + passage_tokens > max_tokens and selected:
            # Token budget reached, avoid overflowing prompt context
            app_logger.debug(
                "Context token budget reached ({curr} + {tokens} > {max_tok}). Stopping evidence selection.",
                curr=current_token_count,
                tokens=passage_tokens,
                max_tok=max_tokens,
            )
            break

        # Record and attach selection index
        enriched = dict(item)
        enriched["domain"] = domain
        enriched["evidence_index"] = len(selected) + 1
        enriched["estimated_tokens"] = passage_tokens

        selected.append(enriched)
        if chunk_id:
            seen_chunk_ids.add(chunk_id)
        seen_snippets.append(full_content)
        current_token_count += passage_tokens

    app_logger.info(
        "Selected {count} {dom} evidence passages ({tokens} estimated tokens) from {cand} candidates.",
        count=len(selected),
        dom=domain,
        tokens=current_token_count,
        cand=len(candidates),
    )
    return selected


def select_medical_evidence(
    candidates: list[dict[str, Any]],
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Select evidence passages strictly from the medical (MedQuAD) domain."""
    return select_evidence_for_domain(
        candidates=candidates,
        domain="medical",
        max_evidence=max_evidence,
        max_tokens=max_tokens,
    )


def select_biomedical_evidence(
    candidates: list[dict[str, Any]],
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Select evidence passages strictly from the biomedical (BioASQ/PubMed) domain."""
    return select_evidence_for_domain(
        candidates=candidates,
        domain="biomedical",
        max_evidence=max_evidence,
        max_tokens=max_tokens,
    )


def select_mixed_evidence(
    medical_candidates: list[dict[str, Any]],
    biomedical_candidates: list[dict[str, Any]],
    max_evidence_per_domain: int = 3,
    max_total_tokens: int = DEFAULT_MIXED_MAX_TOKENS,
    max_per_domain: int | None = None,
) -> list[dict[str, Any]]:
    """Select evidence across both domains with independent selection and provenance.

    Args:
        medical_candidates: Reranked candidates from MedicalPipeline.
        biomedical_candidates: Reranked candidates from BiomedicalPipeline.
        max_evidence_per_domain: Max evidence items per domain (default: 3).
        max_total_tokens: Overall token budget across both domains.
        max_per_domain: Optional alias for max_evidence_per_domain.

    Returns:
        List of selected evidence items interleaved and tagged with provenance.
    """
    effective_max_per_domain = max_per_domain if max_per_domain is not None else max_evidence_per_domain
    domain_token_budget = max_total_tokens // 2

    med_selected = select_medical_evidence(
        candidates=medical_candidates,
        max_evidence=effective_max_per_domain,
        max_tokens=domain_token_budget,
    )

    bio_selected = select_biomedical_evidence(
        candidates=biomedical_candidates,
        max_evidence=effective_max_per_domain,
        max_tokens=domain_token_budget,
    )

    # Interleave combined evidence while maintaining clear domain tags
    combined: list[dict[str, Any]] = []
    max_len = max(len(med_selected), len(bio_selected))
    counter = 1

    for i in range(max_len):
        if i < len(med_selected):
            item = dict(med_selected[i])
            item["global_evidence_index"] = counter
            combined.append(item)
            counter += 1
        if i < len(bio_selected):
            item = dict(bio_selected[i])
            item["global_evidence_index"] = counter
            combined.append(item)
            counter += 1

    return combined
