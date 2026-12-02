"""BM25 Lexical Keyword Retrieval Engine for Evidentara.

Implements BM25Okapi retrieval tailored for clinical and biomedical text.
Uses specialized tokenization that preserves gene names, scientific acronyms,
chemical formulas, and critical clinical negation words ('no', 'not', 'without').
Stores tokenized indices and metadata in a reproducible, secure JSON/JSONL format
without relying on untrusted Python pickle files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.core.logger import app_logger

# Clinical and scientific negation words that must NEVER be removed as stopwords
CRITICAL_NEGATION_WORDS = {
    "no",
    "not",
    "without",
    "none",
    "neither",
    "nor",
    "never",
    "non",
    "negative",
    "unlikely",
    "denies",
    "denied",
}

# General English stopwords (excluding critical clinical negations)
STANDARD_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "would", "you", "your", "yours", "yourself", "yourselves",
} - CRITICAL_NEGATION_WORDS

# Regex to preserve biological identifiers, hyphenated terms, and numbers (e.g. p53, CRISPR-Cas9, miR-21)
TOKEN_PATTERN = re.compile(r"\b[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*\b")


def tokenize_biomedical_text(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize biomedical text preserving gene names, hyphenated entities, and negations.

    Args:
        text: Input query or document content.
        remove_stopwords: Whether to filter non-negation stopwords.

    Returns:
        List of cleaned token strings.
    """
    if not text:
        return []

    # Find tokens matching alphanumeric + hyphen patterns
    raw_tokens = TOKEN_PATTERN.findall(text)
    tokens: list[str] = []

    for raw in raw_tokens:
        clean = raw.strip().lower()
        if not clean or len(clean) < 2 and clean not in {"a", "p"}:
            continue
        if remove_stopwords and clean in STANDARD_STOPWORDS:
            continue
        tokens.append(clean)

    return tokens


class BM25Retriever:
    """Okapi BM25 keyword retrieval engine with non-pickle persistence."""

    def __init__(
        self,
        domain: str = "medical",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Initialize BM25Retriever.

        Args:
            domain: Target domain ('medical' or 'biomedical').
            k1: BM25 term frequency saturation parameter.
            b: BM25 document length normalization parameter.
        """
        self.domain = domain
        self.k1 = k1
        self.b = b
        self.bm25: BM25Okapi | None = None
        self.tokenized_corpus: list[list[str]] = []
        self.chunks_metadata: list[dict[str, Any]] = []
        self.chunk_id_to_idx: dict[str, int] = {}

    def build_from_chunks(self, chunks: list[dict[str, Any]] | Path | str) -> None:
        """Build BM25 index from a list of chunk dicts or a JSONL file path."""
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
            raise ValueError("Cannot build BM25 index from empty chunk list.")

        app_logger.info(
            "Building {dom} BM25 index over {n} chunks...",
            dom=self.domain,
            n=len(chunk_list),
        )

        self.tokenized_corpus = []
        self.chunks_metadata = []
        self.chunk_id_to_idx = {}

        for idx, chunk in enumerate(chunk_list):
            title = str(chunk.get("title") or "")
            content = str(chunk.get("content") or chunk.get("text") or "")
            full_text = f"{title} {content}".strip()

            tokens = tokenize_biomedical_text(full_text)
            self.tokenized_corpus.append(tokens)

            chunk_id = str(chunk.get("chunk_id") or f"chunk_{idx}")
            meta = {
                "chunk_id": chunk_id,
                "parent_doc_id": chunk.get("parent_doc_id") or chunk.get("record_id"),
                "domain": chunk.get("domain") or self.domain,
                "title": title,
                "content": content,
                "token_count": chunk.get("token_count", len(tokens)),
                "source_name": chunk.get("source_name", "Unknown"),
                "source_url": chunk.get("source_url", ""),
                "pmid": chunk.get("pmid"),
                "license": chunk.get("license", ""),
            }
            self.chunks_metadata.append(meta)
            self.chunk_id_to_idx[chunk_id] = idx

        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        app_logger.info("{dom} BM25 index successfully constructed.", dom=self.domain)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Perform BM25 keyword search returning ranked chunks with metadata."""
        if self.bm25 is None or not self.tokenized_corpus:
            raise RuntimeError(f"{self.domain} BM25 index is not initialized or built.")

        query_tokens = tokenize_biomedical_text(query)
        if not query_tokens:
            return []

        doc_scores = self.bm25.get_scores(query_tokens)

        # Pair scores with chunk indices
        scored_indices = [
            (idx, float(score))
            for idx, score in enumerate(doc_scores)
            if score > 0.0
        ]
        # Sort descending by score
        scored_indices.sort(key=lambda x: x[1], reverse=True)
        top_matches = scored_indices[:top_k]

        results: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(top_matches, start=1):
            chunk_meta = self.chunks_metadata[idx]
            results.append(
                {
                    "chunk_id": chunk_meta["chunk_id"],
                    "document_id": chunk_meta["parent_doc_id"],
                    "domain": chunk_meta["domain"],
                    "rank": rank,
                    "score": round(score, 4),
                    "title": chunk_meta["title"],
                    "snippet": chunk_meta["content"],
                    "source_name": chunk_meta["source_name"],
                    "source_url": chunk_meta["source_url"],
                    "pmid": chunk_meta.get("pmid"),
                    "license": chunk_meta.get("license", ""),
                }
            )

        return results

    def save(self, target_dir: Path | str) -> None:
        """Persist the BM25 index in a secure, human-readable format without pickle."""
        dest = Path(target_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)

        if self.bm25 is None:
            raise RuntimeError("Cannot save uninitialized BM25 index.")

        # Save metadata and parameters
        metadata = {
            "domain": self.domain,
            "total_chunks": len(self.chunks_metadata),
            "k1": self.k1,
            "b": self.b,
            "avgdl": float(self.bm25.avgdl),
            "corpus_size": self.bm25.corpus_size,
        }
        with (dest / "bm25_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # Save chunk metadata JSONL
        with (dest / "chunks_metadata.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for chunk_meta in self.chunks_metadata:
                f.write(json.dumps(chunk_meta, ensure_ascii=False) + "\n")

        # Save tokenized corpus JSONL for reproducible fast reconstruction
        with (dest / "tokenized_corpus.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for tokens in self.tokenized_corpus:
                f.write(json.dumps(tokens, ensure_ascii=False) + "\n")

        app_logger.info("Persisted {dom} BM25 index to {dest}", dom=self.domain, dest=dest)

    def load(self, target_dir: Path | str) -> None:
        """Load and reconstruct the BM25 index without pickle."""
        src = Path(target_dir).resolve()
        meta_file = src / "bm25_metadata.json"
        chunks_file = src / "chunks_metadata.jsonl"
        corpus_file = src / "tokenized_corpus.jsonl"

        if not (meta_file.exists() and chunks_file.exists() and corpus_file.exists()):
            raise FileNotFoundError(f"Missing required BM25 index files in {src}")

        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)
            self.domain = meta.get("domain", self.domain)
            self.k1 = meta.get("k1", 1.5)
            self.b = meta.get("b", 0.75)

        self.chunks_metadata = []
        self.chunk_id_to_idx = {}
        with chunks_file.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    item = json.loads(line.strip())
                    self.chunks_metadata.append(item)
                    self.chunk_id_to_idx[item["chunk_id"]] = idx

        self.tokenized_corpus = []
        with corpus_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.tokenized_corpus.append(json.loads(line.strip()))

        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        app_logger.info(
            "Loaded {dom} BM25 index from {src} ({n} chunks)",
            dom=self.domain,
            src=src,
            n=len(self.chunks_metadata),
        )


# Standalone functional API wrappers specified in prompt
def build_bm25_index(chunks_path: Path | str, output_dir: Path | str, domain: str = "medical") -> BM25Retriever:
    """Build and save a BM25 index from a chunks JSONL file."""
    retriever = BM25Retriever(domain=domain)
    retriever.build_from_chunks(chunks_path)
    retriever.save(output_dir)
    return retriever


def search_bm25(index: BM25Retriever, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Execute search query against a loaded BM25Retriever."""
    return index.search(query=query, top_k=top_k)


def save_bm25_metadata(index: BM25Retriever, output_dir: Path | str) -> None:
    """Persist BM25 index metadata."""
    index.save(output_dir)


def load_bm25_index(index_dir: Path | str, domain: str = "medical") -> BM25Retriever:
    """Load an existing BM25 index from disk."""
    retriever = BM25Retriever(domain=domain)
    retriever.load(index_dir)
    return retriever
