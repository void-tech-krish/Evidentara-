"""Citation attribution, formatting, and validation module for Evidentara Phase 4.

Responsible for:
- Mapping retrieved evidence passages to stable source tags ([S1], [S2], ...).
- Injecting domain attribution and citation headers into prompt contexts.
- Extracting and mathematically validating cited source IDs from LLM outputs.
- Sanitizing hallucinated/invented citation tokens ([SX] that do not exist).
- Stripping internal model reasoning traces (<think>...</think> tags).
- Generating structured metadata dictionaries for the FastAPI response payload.
"""

from __future__ import annotations

import re
from typing import Any

from app.core.logger import app_logger

# Strict citation block grammar: [S1], [S1][S2], [S1, S2], [S1, S2, S3] (strict S<digits> tokens)
CITATION_PATTERN = re.compile(r"\[(\s*S\d+\s*(?:,\s*S\d+\s*)*)\]")
_SINGLE_SID_PATTERN = re.compile(r"S(\d+)")
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_model_thinking(text: str) -> str:
    """Remove internal thinking or reasoning traces (<think>...</think>) emitted by the LLM."""
    if not text:
        return ""
    cleaned = THINK_PATTERN.sub("", text)
    return cleaned.strip()


def prepare_evidence_context(
    evidence_chunks: list[dict[str, Any]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Format evidence passages into numbered context blocks for prompt injection.

    Args:
        evidence_chunks: Selected evidence items.

    Returns:
        tuple containing:
        - formatted_context_str: Text string for LLM system/user prompt.
        - source_map: Dictionary mapping 'S1', 'S2', ... to original chunk metadata.
    """
    if not evidence_chunks:
        return "", {}

    context_blocks: list[str] = []
    source_map: dict[str, dict[str, Any]] = {}

    for idx, chunk in enumerate(evidence_chunks, start=1):
        source_id = f"S{idx}"
        title = str(chunk.get("title") or "Untitled Document").strip()
        domain = str(chunk.get("domain") or "medical").capitalize()
        source_name = str(chunk.get("source_name") or "Knowledge Base").strip()
        source_url = str(chunk.get("source_url") or "").strip()
        pmid = chunk.get("pmid")
        snippet = str(chunk.get("snippet") or chunk.get("text") or "").strip()

        meta_parts = [f"Domain: {domain}", f"Source: {source_name}"]
        if pmid:
            meta_parts.append(f"PMID: {pmid}")
        meta_parts.append(f"Title: {title}")

        header = f"[{source_id}] ({' | '.join(meta_parts)})"
        block = f"{header}\n{snippet}"
        context_blocks.append(block)

        # Store full passage text in source_map so downstream Phase 5 NLI receives complete premise context
        source_map[source_id] = {
            "source_id": source_id,
            "document_id": chunk.get("document_id", ""),
            "chunk_id": chunk.get("chunk_id", ""),
            "domain": chunk.get("domain", "medical"),
            "title": title,
            "source_name": source_name,
            "source_url": source_url,
            "pmid": pmid,
            "snippet": snippet,
            "reranker_score": chunk.get("reranker_score") or chunk.get("score"),
            "score": chunk.get("reranker_score") or chunk.get("score"),
            "rank": chunk.get("rank"),
        }

    formatted_context_str = "\n\n".join(context_blocks)
    return formatted_context_str, source_map


def extract_cited_source_ids(answer_text: str) -> list[str]:
    """Extract unique source IDs ('S1', 'S2', ...) across single and comma-separated citation tags."""
    if not answer_text:
        return []
    seen: set[str] = set()
    ordered_ids: list[str] = []
    for block in CITATION_PATTERN.findall(answer_text):
        for num in _SINGLE_SID_PATTERN.findall(block):
            sid = f"S{num}"
            if sid not in seen:
                seen.add(sid)
                ordered_ids.append(sid)
    return ordered_ids


def validate_and_sanitize_citations(
    answer_text: str,
    source_map: dict[str, dict[str, Any]],
) -> tuple[str, list[str], list[str]]:
    """Validate citations against available sources and purge fabricated source tags."""
    clean_text = strip_model_thinking(answer_text)
    all_found_ids = extract_cited_source_ids(clean_text)

    valid_ids: list[str] = []
    invalid_ids: list[str] = []

    for sid in all_found_ids:
        if sid in source_map:
            valid_ids.append(sid)
        else:
            invalid_ids.append(sid)

    def _sanitize_block(match: re.Match[str]) -> str:
        kept: list[str] = []
        for num in _SINGLE_SID_PATTERN.findall(match.group(1)):
            sid = f"S{num}"
            if sid in source_map:
                if sid not in kept:
                    kept.append(sid)
            else:
                app_logger.warning("Purging hallucinated citation [{bad}] from LLM answer.", bad=sid)
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    sanitized_text = CITATION_PATTERN.sub(_sanitize_block, clean_text)
    sanitized_text = re.sub(r" +", " ", sanitized_text).strip()
    sanitized_text = re.sub(r" +([,.;:?])", r"\1", sanitized_text)

    return sanitized_text, valid_ids, invalid_ids


def build_structured_sources(
    cited_ids: list[str],
    source_map: dict[str, dict[str, Any]],
    fallback_to_all: bool = False,
) -> list[dict[str, Any]]:
    """Build the API-compliant sources payload preserving full snippets and cited provenance."""
    cited_set = set(cited_ids)
    target_ids = cited_ids
    if not target_ids and fallback_to_all:
        target_ids = list(source_map.keys())

    sources: list[dict[str, Any]] = []
    for sid in target_ids:
        if sid in source_map:
            meta = source_map[sid]
            sources.append(
                {
                    "source_id": meta["source_id"],
                    "domain": meta.get("domain", "medical"),
                    "title": meta.get("title", ""),
                    "source_name": meta.get("source_name", ""),
                    "source_url": meta.get("source_url", ""),
                    "pmid": meta.get("pmid"),
                    "chunk_id": meta.get("chunk_id", ""),
                    "document_id": meta.get("document_id", ""),
                    "reranker_score": meta.get("reranker_score") if meta.get("reranker_score") is not None else meta.get("score"),
                    "snippet": meta.get("snippet", ""),
                    "cited": sid in cited_set,
                }
            )

    return sources
