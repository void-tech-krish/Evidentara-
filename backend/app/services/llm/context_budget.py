"""Shared context-window budgeting while preserving citation IDs and source metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.services.llm.citation_formatter import prepare_evidence_context


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count from text (~1.35 tokens per whitespace word)."""
    if not text:
        return 0
    return max(1, int(len(text.strip().split()) * 1.35))


@dataclass(frozen=True)
class BudgetedEvidenceResult:
    """Formatted evidence context paired with provenance of kept and omitted sources."""

    formatted_context: str
    source_map: dict[str, dict[str, Any]]
    kept_evidence_ids: list[str]
    omitted_evidence_ids: list[str]
    estimated_input_tokens: int
    context_truncated: bool


def prepare_budgeted_evidence(
    *,
    evidence_chunks: list[dict[str, Any]],
    question: str,
    system_prompt: str,
    context_limit_tokens: int,
    max_generation_tokens: int,
    instruction_overhead_tokens: int = 350,
) -> BudgetedEvidenceResult:
    """Prepare prompt evidence respecting provider context limits without splitting citation IDs.

    Preserves the canonical sequential tags ([S1], [S2], ...) by trimming only trailing
    lower-priority passages when the prompt would overflow `context_limit_tokens`.
    """
    if not evidence_chunks:
        return BudgetedEvidenceResult(
            formatted_context="",
            source_map={},
            kept_evidence_ids=[],
            omitted_evidence_ids=[],
            estimated_input_tokens=estimate_tokens(question) + estimate_tokens(system_prompt),
            context_truncated=False,
        )

    fixed_tokens = (
        estimate_tokens(question)
        + estimate_tokens(system_prompt)
        + instruction_overhead_tokens
        + max(256, max_generation_tokens)
    )
    available_evidence_budget = max(512, context_limit_tokens - fixed_tokens)

    # First format full list so canonical IDs [S1]..[SN] stay exact
    full_context, full_source_map = prepare_evidence_context(evidence_chunks)
    if estimate_tokens(full_context) <= available_evidence_budget:
        kept_ids = [f"[{sid}]" for sid in full_source_map]
        return BudgetedEvidenceResult(
            formatted_context=full_context,
            source_map=full_source_map,
            kept_evidence_ids=kept_ids,
            omitted_evidence_ids=[],
            estimated_input_tokens=estimate_tokens(question) + estimate_tokens(system_prompt) + estimate_tokens(full_context),
            context_truncated=False,
        )

    # Trim trailing lower-ranked passages while keeping at least the top passage intact
    kept_chunks: list[dict[str, Any]] = []
    omitted_ids: list[str] = []
    running_tokens = 0

    for idx, chunk in enumerate(evidence_chunks, start=1):
        sid = f"[S{idx}]"
        chunk_text = str(chunk.get("title") or "") + "\n" + str(chunk.get("snippet") or chunk.get("text") or "")
        chunk_tokens = estimate_tokens(chunk_text) + 25
        if kept_chunks and (running_tokens + chunk_tokens > available_evidence_budget):
            omitted_ids.append(sid)
            continue
        kept_chunks.append(chunk)
        running_tokens += chunk_tokens

    formatted_ctx, kept_source_map = prepare_evidence_context(kept_chunks)
    kept_ids = [f"[{sid}]" for sid in kept_source_map]
    return BudgetedEvidenceResult(
        formatted_context=formatted_ctx,
        source_map=kept_source_map,
        kept_evidence_ids=kept_ids,
        omitted_evidence_ids=omitted_ids,
        estimated_input_tokens=estimate_tokens(question) + estimate_tokens(system_prompt) + estimate_tokens(formatted_ctx),
        context_truncated=bool(omitted_ids),
    )
