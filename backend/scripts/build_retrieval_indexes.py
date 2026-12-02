"""CLI script to build BM25 and Dense FAISS retrieval indexes for Evidentara.

Supports building medical, biomedical, or all domain retrieval indexes with
progress tracking, chunk generation, embedding encoding, and manifest generation.

Usage:
    python scripts/build_retrieval_indexes.py --domain biomedical
    python scripts/build_retrieval_indexes.py --domain medical
    python scripts/build_retrieval_indexes.py --domain all [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loguru import logger

from app.retrieval.bm25 import build_bm25_index
from app.retrieval.chunking import chunk_corpus_file
from app.retrieval.dense_retrieval import build_dense_index
from app.retrieval.manifest import create_index_manifest, save_index_manifest


def build_domain_index(
    domain: str,
    backend_root: Path,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
    batch_size: int = 64,
    device: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute complete index construction workflow for a specified domain."""
    start_time = time.perf_counter()
    logger.info(f"[{domain.upper()}] Starting retrieval index pipeline...")

    # Define paths
    input_doc_file = backend_root / "data" / "processed" / domain / f"{domain}_documents.jsonl"
    chunk_file = backend_root / "data" / "processed" / "chunks" / f"{domain}_chunks.jsonl"
    index_dir = backend_root / "storage" / "indexes" / domain
    manifest_file = index_dir / "index_manifest.json"

    if not input_doc_file.exists():
        raise FileNotFoundError(f"Source document file not found: {input_doc_file}")

    # Check for existing indexes
    bm25_meta = index_dir / "bm25_metadata.json"
    dense_faiss = index_dir / "dense_faiss.index"
    if bm25_meta.exists() and dense_faiss.exists() and manifest_file.exists() and not force:
        logger.warning(
            f"[{domain.upper()}] Existing index found in {index_dir}. "
            "Skipping construction (use --force to rebuild)."
        )
        return {
            "domain": domain,
            "status": "skipped_existing",
            "index_dir": str(index_dir),
            "manifest_file": str(manifest_file),
        }

    index_dir.mkdir(parents=True, exist_ok=True)

    # 1. Document Chunking
    logger.info(f"[{domain.upper()}] Step 1/3: Chunking documents from {input_doc_file.name}...")
    chunk_stats = chunk_corpus_file(
        input_file=input_doc_file,
        output_file=chunk_file,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info(
        f"[{domain.upper()}] Chunking complete: {chunk_stats['unique_valid_documents']} docs -> "
        f"{chunk_stats['total_chunks_generated']} chunks (avg tokens: {chunk_stats['average_tokens_per_chunk']})"
    )

    # 2. BM25 Lexical Index
    logger.info(f"[{domain.upper()}] Step 2/3: Building BM25 Okapi index...")
    t_bm25_start = time.perf_counter()
    build_bm25_index(
        chunks_path=chunk_file,
        output_dir=index_dir,
        domain=domain,
    )
    t_bm25 = time.perf_counter() - t_bm25_start
    logger.info(f"[{domain.upper()}] BM25 index built and persisted in {t_bm25:.2f}s")

    # 3. Dense FAISS Semantic Index
    logger.info(f"[{domain.upper()}] Step 3/3: Generating embeddings & building FAISS index...")
    t_dense_start = time.perf_counter()
    dense_retriever = build_dense_index(
        chunks_path=chunk_file,
        output_dir=index_dir,
        domain=domain,
        batch_size=batch_size,
    )
    t_dense = time.perf_counter() - t_dense_start
    logger.info(f"[{domain.upper()}] Dense FAISS index built and persisted in {t_dense:.2f}s")

    # 4. Manifest Generation
    dataset_name = "MedQuAD (NIH 12 Institutes)" if domain == "medical" else "BioASQ 8B + PubMed Literature"
    manifest = create_index_manifest(
        domain=domain,
        source_dataset_name=dataset_name,
        source_file_path=input_doc_file,
        source_document_count=chunk_stats["total_scanned_documents"],
        unique_document_count=chunk_stats["unique_valid_documents"],
        chunk_count=chunk_stats["total_chunks_generated"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=dense_retriever.model_name,
        embedding_dimension=dense_retriever.dimension,
        faiss_index_type="IndexFlatIP_with_IndexIDMap2",
        index_files={
            "bm25_metadata": "bm25_metadata.json",
            "bm25_chunks": "chunks_metadata.jsonl",
            "bm25_tokens": "tokenized_corpus.jsonl",
            "dense_index": "dense_faiss.index",
            "dense_metadata": "dense_metadata.json",
            "dense_mapping": "id_mapping.json",
        },
    )
    save_index_manifest(manifest, manifest_file)

    total_time = time.perf_counter() - start_time
    logger.info(
        f"[{domain.upper()}] COMPLETE: Index pipeline finished in {total_time:.2f}s "
        f"({chunk_stats['total_chunks_generated']} chunks indexed)"
    )

    return {
        "domain": domain,
        "status": "success",
        "unique_documents": chunk_stats["unique_valid_documents"],
        "total_chunks": chunk_stats["total_chunks_generated"],
        "embedding_model": dense_retriever.model_name,
        "embedding_dimension": dense_retriever.dimension,
        "index_directory": str(index_dir),
        "manifest_path": str(manifest_file),
        "total_duration_seconds": round(total_time, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidentara Retrieval Index Construction Runner")
    parser.add_argument(
        "--domain",
        type=str,
        choices=["medical", "biomedical", "all"],
        default="all",
        help="Target domain to index: 'medical', 'biomedical', or 'all'",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=220,
        help="Chunk token size limit (default: 220)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=40,
        help="Chunk token overlap (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size (default: 64)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for embeddings ('cpu' or 'cuda')",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if index already exists",
    )

    args = parser.parse_args()

    domains = ["medical", "biomedical"] if args.domain == "all" else [args.domain]

    print("\n" + "=" * 65)
    print("EVIDENTARA PHASE 3: HYBRID RETRIEVAL INDEX BUILDER")
    print("=" * 65)

    results = []
    for dom in domains:
        res = build_domain_index(
            domain=dom,
            backend_root=backend_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
            device=args.device,
            force=args.force,
        )
        results.append(res)

    print("\n" + "=" * 65)
    print("INDEX BUILD SUMMARY")
    print("=" * 65)
    for r in results:
        dom = r["domain"].upper()
        if r["status"] == "skipped_existing":
            print(f"[{dom}] Already built. Skipped (use --force to rebuild).")
        else:
            print(f"[{dom}] Successfully indexed:")
            print(f"       - Unique Documents: {r['unique_documents']:,}")
            print(f"       - Total Chunks:     {r['total_chunks']:,}")
            print(f"       - Model:            {r['embedding_model']} ({r['embedding_dimension']}d)")
            print(f"       - Duration:         {r['total_duration_seconds']}s")
            print(f"       - Storage:          {r['index_directory']}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
