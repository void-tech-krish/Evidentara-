"""Cross-Encoder Reranking Module for Evidentara Phase 4.

Provides precision secondary reranking over hybrid-retrieved candidates.
Supports domain-specialized models:
- Medical baseline: cross-encoder/ms-marco-MiniLM-L-6-v2
- Biomedical candidate: ncbi/MedCPT-Cross-Encoder

Features:
- Configurable models and batch sizes.
- Safe CPU-default execution to conserve GPU VRAM and prevent contention with local NLI models.
- Preservation of comprehensive provenance: document ID, chunk ID, domain,
  source URLs, PMIDs, sparse scores, dense scores, RRF scores, and reranker scores.
- Thread-safe caching and memory unloading.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from sentence_transformers import CrossEncoder

from app.core.logger import app_logger

# Prevent Hugging Face symlink warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DEFAULT_MEDICAL_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_BIOMEDICAL_RERANKER = "ncbi/MedCPT-Cross-Encoder"
FALLBACK_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEFAULT_TOP_K_RERANK = 5
DEFAULT_BATCH_SIZE = 16

_loaded_rerankers: dict[str, CrossEncoder] = {}
_reranker_lock = threading.Lock()


def load_reranker(
    model_name: str = DEFAULT_MEDICAL_RERANKER,
    device: str = "cpu",
) -> CrossEncoder:
    """Load and cache a CrossEncoder model using offline-first strategy.

    Args:
        model_name: Hugging Face hub model identifier.
        device: Execution device ('cpu' recommended to preserve GPU VRAM).

    Returns:
        Loaded CrossEncoder instance.
    """
    key = f"{model_name}_{device}"
    with _reranker_lock:
        if key in _loaded_rerankers:
            return _loaded_rerankers[key]

        app_logger.info(
            "Loading Cross-Encoder reranker: '{model}' on device '{dev}'",
            model=model_name,
            dev=device,
        )

        model = None
        # Try local cache first to avoid sandbox network timeouts
        try:
            model = CrossEncoder(model_name, device=device, local_files_only=True)
        except Exception as e_local:
            app_logger.debug(
                "Local-only load for '{model}' unfulfilled ({err}). Trying standard load.",
                model=model_name,
                err=str(e_local),
            )
            try:
                model = CrossEncoder(model_name, device=device, local_files_only=False)
            except Exception as e_net:
                if model_name != FALLBACK_RERANKER:
                    app_logger.warning(
                        "Failed loading primary reranker '{model}': {err}. Falling back to '{fb}'.",
                        model=model_name,
                        err=str(e_net),
                        fb=FALLBACK_RERANKER,
                    )
                    return load_reranker(FALLBACK_RERANKER, device=device)
                raise RuntimeError(
                    f"Unable to load reranker '{model_name}': {e_net}"
                ) from e_net

        _loaded_rerankers[key] = model
        app_logger.info("Reranker '{model}' ready for inference.", model=model_name)
        return model


def unload_reranker(model_name: str | None = None) -> None:
    """Evict cached reranker models to free host memory."""
    with _reranker_lock:
        if model_name is None:
            _loaded_rerankers.clear()
            app_logger.info("All Cross-Encoder models unloaded from memory.")
        else:
            keys_to_remove = [k for k in _loaded_rerankers if k.startswith(model_name)]
            for k in keys_to_remove:
                del _loaded_rerankers[k]
            app_logger.info("Unloaded Cross-Encoder model keys: {keys}", keys=keys_to_remove)


def rerank_documents(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str | None = None,
    top_k: int = DEFAULT_TOP_K_RERANK,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Rerank retrieval candidate passages using a Cross-Encoder.

    Preserves full retrieval provenance:
    - Original document_id, chunk_id, domain, title, snippet, source_name, source_url, pmid.
    - BM25 score/rank, dense score/rank, RRF score, and new reranker_score.

    Args:
        query: User search question or clinical inquiry.
        candidates: List of retrieved evidence candidate dictionaries.
        model_name: Cross-Encoder model name. Defaults to medical baseline.
        top_k: Number of highest-ranked items to return.
        batch_size: Cross-Encoder batch inference size.
        device: Compute device ('cpu' by default).

    Returns:
        List of reranked candidate dictionaries sorted by descending reranker_score.
    """
    clean_query = query.strip()
    if not clean_query or not candidates:
        return []

    target_model = model_name or DEFAULT_MEDICAL_RERANKER
    encoder = load_reranker(target_model, device=device)

    # Form query-document pairs for Cross-Encoder scoring
    pairs: list[tuple[str, str]] = []
    for c in candidates:
        title = str(c.get("title") or "").strip()
        snippet = str(c.get("snippet") or c.get("text") or "").strip()
        doc_text = f"{title}\n{snippet}".strip() if title else snippet
        pairs.append((clean_query, doc_text))

    try:
        raw_scores = encoder.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )
    except Exception as e:
        app_logger.error("Reranker scoring failed: {err}", err=str(e))
        raise RuntimeError(f"Cross-Encoder inference failed: {e}") from e

    # Re-package candidates with reranker score and original provenance
    scored_candidates: list[dict[str, Any]] = []
    for idx, (item, score) in enumerate(zip(candidates, raw_scores, strict=False)):
        enriched = dict(item)
        enriched["original_rank"] = item.get("rank", idx + 1)
        enriched["rrf_score"] = item.get("rrf_score", item.get("score"))
        enriched["reranker_score"] = float(score)
        enriched["reranker_model"] = target_model
        scored_candidates.append(enriched)

    # Sort descending by reranker_score
    scored_candidates.sort(key=lambda x: x["reranker_score"], reverse=True)

    # Re-assign 1-indexed ranks and slice top_k
    final_results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored_candidates[:top_k], start=1):
        item["rank"] = rank
        item["rerank_rank"] = rank
        final_results.append(item)

    return final_results


def rerank_medical(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K_RERANK,
    model_name: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Rerank medical domain candidates using clinical/general Cross-Encoder."""
    selected_model = model_name or DEFAULT_MEDICAL_RERANKER
    return rerank_documents(
        query=query,
        candidates=candidates,
        model_name=selected_model,
        top_k=top_k,
        batch_size=batch_size,
        device=device,
    )


def rerank_biomedical(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K_RERANK,
    model_name: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Rerank biomedical domain candidates using MedCPT Cross-Encoder."""
    selected_model = model_name or DEFAULT_BIOMEDICAL_RERANKER
    return rerank_documents(
        query=query,
        candidates=candidates,
        model_name=selected_model,
        top_k=top_k,
        batch_size=batch_size,
        device=device,
    )


class CrossEncoderReranker:
    """Class wrapper for backward compatibility."""

    def __init__(self, model_name: str = DEFAULT_MEDICAL_RERANKER, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = DEFAULT_TOP_K_RERANK,
    ) -> list[dict[str, Any]]:
        """Score and rerank candidate passages."""
        return rerank_documents(
            query=query,
            candidates=documents,
            model_name=self.model_name,
            top_k=top_k,
            device=self.device,
        )
