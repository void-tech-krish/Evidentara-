"""Dense Vector Semantic Retrieval Engine with FAISS Indexing for Evidentara.

Generates normalized sentence embeddings using sentence-transformers/all-MiniLM-L6-v2
and builds high-performance FAISS IndexFlatIP + IndexIDMap2 vector indices for exact
cosine similarity search. Strictly isolates Medical and Biomedical vector spaces.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.logger import app_logger

# Suppress Hugging Face symlinks warning on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 64


def get_default_device() -> str:
    """Determine safe embedding device. Defaults to CPU to preserve memory alongside local NLI verification models."""
    configured = os.environ.get("EVIDENTARA_EMBEDDING_DEVICE", "").lower().strip()
    if configured == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> SentenceTransformer:
    """Load SentenceTransformer model with local cache fallback."""
    dev = device or get_default_device()
    app_logger.info("Loading embedding model '{model}' on device '{dev}'", model=model_name, dev=dev)
    try:
        # Try local files first to prevent unnecessary network polling
        model = SentenceTransformer(model_name, device=dev, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, device=dev, local_files_only=False)
    return model


def embed_documents(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = True,
) -> np.ndarray:
    """Generate L2-normalized embeddings for a list of document strings."""
    if not texts:
        return np.empty((0, model.get_sentence_embedding_dimension()), dtype=np.float32)

    # Replace empty strings with a single space to avoid empty tensor issues
    sanitized = [t if t and t.strip() else " " for t in texts]

    embeddings = model.encode(
        sanitized,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """Generate single L2-normalized query embedding with shape (1, dimension)."""
    clean_query = query.strip() or " "
    emb = model.encode(
        [clean_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return emb.astype(np.float32)


class DenseRetriever:
    """Dense vector retriever using Sentence Transformers and FAISS IndexIDMap2."""

    def __init__(
        self,
        domain: str = "medical",
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        device: str | None = None,
    ) -> None:
        """Initialize DenseRetriever."""
        self.domain = domain
        self.model_name = model_name
        self.dimension = dimension
        self.device = device or get_default_device()

        self.model: SentenceTransformer | None = None
        self.index: faiss.IndexIDMap2 | None = None

        self.id_to_chunk_id: dict[int, str] = {}
        self.chunk_id_to_id: dict[str, int] = {}
        self.chunks_metadata: dict[str, dict[str, Any]] = {}

    def _ensure_model_loaded(self) -> SentenceTransformer:
        """Lazy-load the embedding model."""
        if self.model is None:
            self.model = load_embedding_model(self.model_name, self.device)
        return self.model

    def build_from_chunks(
        self,
        chunks: list[dict[str, Any]] | Path | str,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        """Build FAISS vector index from chunk dictionaries or a JSONL file."""
        chunk_list: list[dict[str, Any]] = []
        if isinstance(chunks, (str, Path)):
            chunk_path = Path(chunks).resolve()
            if not chunk_path.exists():
                raise FileNotFoundError(f"Chunk file not found: {chunk_path}")
            with chunk_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        chunk_list.append(json.loads(line.strip()))
        else:
            chunk_list = chunks

        if not chunk_list:
            raise ValueError(f"Cannot build {self.domain} dense index from empty chunks.")

        app_logger.info(
            "Building {dom} Dense FAISS index over {n} chunks (batch_size={bs})...",
            dom=self.domain,
            n=len(chunk_list),
            bs=batch_size,
        )

        model = self._ensure_model_loaded()

        texts: list[str] = []
        self.id_to_chunk_id = {}
        self.chunk_id_to_id = {}
        self.chunks_metadata = {}

        for idx, chunk in enumerate(chunk_list):
            chunk_id = str(chunk.get("chunk_id") or f"chunk_{idx}")
            title = str(chunk.get("title") or "")
            content = str(chunk.get("content") or chunk.get("text") or "")
            # Represent document by Title + Content for dense embedding
            rep_text = f"{title}\n{content}".strip() if title else content.strip()
            texts.append(rep_text)

            self.id_to_chunk_id[idx] = chunk_id
            self.chunk_id_to_id[chunk_id] = idx
            self.chunks_metadata[chunk_id] = {
                "chunk_id": chunk_id,
                "parent_doc_id": chunk.get("parent_doc_id") or chunk.get("record_id"),
                "domain": chunk.get("domain") or self.domain,
                "title": title,
                "content": content,
                "token_count": chunk.get("token_count", 0),
                "source_name": chunk.get("source_name", "Unknown"),
                "source_url": chunk.get("source_url", ""),
                "pmid": chunk.get("pmid"),
                "license": chunk.get("license", ""),
            }

        # Generate normalized dense embeddings
        embeddings = embed_documents(model, texts, batch_size=batch_size, show_progress=True)
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}"
            )

        # Initialize FAISS IndexFlatIP wrapped in IndexIDMap2 for exact cosine similarity
        flat_index = faiss.IndexFlatIP(self.dimension)
        id_index = faiss.IndexIDMap2(flat_index)

        int_ids = np.arange(len(chunk_list), dtype=np.int64)
        id_index.add_with_ids(embeddings, int_ids)

        self.index = id_index
        app_logger.info(
            "{dom} FAISS dense index successfully created with {n} vectors.",
            dom=self.domain,
            n=self.index.ntotal,
        )

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search dense vector index returning top-k semantically closest chunks."""
        if self.index is None or self.index.ntotal == 0:
            raise RuntimeError(f"{self.domain} dense index is not built or empty.")

        model = self._ensure_model_loaded()
        q_emb = embed_query(model, query)

        scores, match_ids = self.index.search(q_emb, top_k)

        results: list[dict[str, Any]] = []
        for rank, (score, int_id) in enumerate(zip(scores[0], match_ids[0], strict=False), start=1):
            if int_id == -1:
                continue
            chunk_id = self.id_to_chunk_id.get(int(int_id))
            if not chunk_id or chunk_id not in self.chunks_metadata:
                continue

            meta = self.chunks_metadata[chunk_id]
            results.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": meta["parent_doc_id"],
                    "domain": meta["domain"],
                    "rank": rank,
                    "score": round(float(score), 4),
                    "title": meta["title"],
                    "snippet": meta["content"],
                    "source_name": meta["source_name"],
                    "source_url": meta["source_url"],
                    "pmid": meta.get("pmid"),
                    "license": meta.get("license", ""),
                }
            )

        return results

    def save(self, target_dir: Path | str) -> None:
        """Persist FAISS index, integer ID mappings, and chunk metadata to disk."""
        dest = Path(target_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            raise RuntimeError("Cannot save uninitialized dense index.")

        index_file = dest / "dense_faiss.index"
        faiss.write_index(self.index, str(index_file))

        metadata = {
            "domain": self.domain,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "total_vectors": int(self.index.ntotal),
            "metric": "cosine_similarity_via_inner_product",
            "index_type": "IndexFlatIP_with_IndexIDMap2",
            "device": self.device,
        }
        with (dest / "dense_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        mapping_file = dest / "id_mapping.json"
        with mapping_file.open("w", encoding="utf-8") as f:
            # Map string int -> chunk_id
            json.dump({str(k): v for k, v in self.id_to_chunk_id.items()}, f, indent=2)

        chunks_file = dest / "chunks_metadata.jsonl"
        with chunks_file.open("w", encoding="utf-8", newline="\n") as f:
            for meta in self.chunks_metadata.values():
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")

        app_logger.info("Saved {dom} dense FAISS index to {dest}", dom=self.domain, dest=dest)

    def load(self, target_dir: Path | str) -> None:
        """Load FAISS index, ID mappings, and chunk metadata from disk."""
        src = Path(target_dir).resolve()
        index_file = src / "dense_faiss.index"
        meta_file = src / "dense_metadata.json"
        map_file = src / "id_mapping.json"
        chunks_file = src / "chunks_metadata.jsonl"

        if not (index_file.exists() and meta_file.exists() and map_file.exists() and chunks_file.exists()):
            raise FileNotFoundError(f"Missing required dense index files in {src}")

        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)
            self.domain = meta.get("domain", self.domain)
            self.model_name = meta.get("model_name", self.model_name)
            self.dimension = meta.get("dimension", self.dimension)

        self.index = faiss.read_index(str(index_file))

        with map_file.open("r", encoding="utf-8") as f:
            str_map = json.load(f)
            self.id_to_chunk_id = {int(k): v for k, v in str_map.items()}
            self.chunk_id_to_id = {v: int(k) for k, v in str_map.items()}

        self.chunks_metadata = {}
        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line.strip())
                    self.chunks_metadata[item["chunk_id"]] = item

        app_logger.info(
            "Loaded {dom} dense FAISS index from {src} ({n} vectors)",
            dom=self.domain,
            src=src,
            n=self.index.ntotal,
        )


# Standalone functional API wrappers specified in prompt
def build_dense_index(
    chunks_path: Path | str,
    output_dir: Path | str,
    domain: str = "medical",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> DenseRetriever:
    """Build and save a Dense FAISS index from a chunks JSONL file."""
    retriever = DenseRetriever(domain=domain, model_name=model_name)
    retriever.build_from_chunks(chunks_path, batch_size=batch_size)
    retriever.save(output_dir)
    return retriever


def search_dense(index: DenseRetriever, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Execute vector search query against a loaded DenseRetriever."""
    return index.search(query=query, top_k=top_k)


def save_dense_index(index: DenseRetriever, output_dir: Path | str) -> None:
    """Persist dense index to disk."""
    index.save(output_dir)


def load_dense_index(
    index_dir: Path | str,
    domain: str = "medical",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> DenseRetriever:
    """Load an existing dense FAISS index from disk."""
    retriever = DenseRetriever(domain=domain, model_name=model_name)
    retriever.load(index_dir)
    return retriever
