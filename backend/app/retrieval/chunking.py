"""Document-aware semantic chunking engine for Evidentara.

Splits medical and biomedical documents into token-bounded chunks while strictly
preserving document titles, parent relationships, PMIDs, source attribution, and
licensing metadata. Respects sentence boundaries to prevent truncating scientific facts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.core.logger import app_logger

# Suppress Hugging Face symlink warning on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DEFAULT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class DocumentChunk:
    """Structured representation of a retrieval document chunk."""

    chunk_id: str
    parent_doc_id: str
    chunk_index: int
    total_chunks: int
    domain: str
    title: str
    content: str
    token_count: int
    source_name: str
    source_url: str
    source_dataset: str
    license: str
    pmid: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert chunk to a JSON-serializable dictionary."""
        return asdict(self)


class DocumentChunker:
    """Document-aware chunker with sentence boundary preservation and tokenizer integration."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        tokenizer_name: str = DEFAULT_TOKENIZER_MODEL,
    ) -> None:
        """Initialize DocumentChunker.

        Args:
            chunk_size: Target maximum token count per chunk (default: 220).
            chunk_overlap: Number of tokens to overlap between adjacent chunks (default: 40).
            tokenizer_name: Hugging Face tokenizer identifier.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer_name = tokenizer_name
        self._tokenizer: Any = None
        self._load_tokenizer()

    def _load_tokenizer(self) -> None:
        """Attempt to load HuggingFace tokenizer with graceful offline-first loading."""
        try:
            from transformers import AutoTokenizer

            # Try loading cached local files first to avoid network timeouts
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.tokenizer_name,
                    local_files_only=True,
                )
                return
            except Exception:
                pass

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name,
                local_files_only=False,
            )
        except Exception as exc:
            app_logger.warning(
                "Could not initialize tokenizer '{model}': {err}. Using heuristic fallback.",
                model=self.tokenizer_name,
                err=str(exc),
            )
            self._tokenizer = None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the tokenizer or whitespace heuristic."""
        if not text or not text.strip():
            return 0
        if self._tokenizer is not None:
            try:
                return len(self._tokenizer.tokenize(text))
            except Exception:
                pass
        # Fallback estimation: ~1 word ≈ 1.3 tokens in biomedical text
        words = len(text.split())
        return max(1, int(words * 1.3))

    def split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences while respecting scientific abbreviations."""
        if not text or not text.strip():
            return []

        # Replace common abbreviations temporarily to avoid incorrect splits
        protected = text
        replacements = {
            "et al.": "et_al_PROTECTED",
            "e.g.": "e_g_PROTECTED",
            "i.e.": "i_e_PROTECTED",
            "Fig.": "Fig_PROTECTED",
            "Tab.": "Tab_PROTECTED",
            "Ref.": "Ref_PROTECTED",
            "Dr.": "Dr_PROTECTED",
            "vs.": "vs_PROTECTED",
        }
        for abbr, placeholder in replacements.items():
            protected = protected.replace(abbr, placeholder)

        # Split on sentence boundaries: periods, exclamation marks, question marks, newlines
        parts = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=[A-Z0-9\-])", protected)
        sentences: list[str] = []
        for part in parts:
            restored = part.strip()
            for abbr, placeholder in replacements.items():
                restored = restored.replace(placeholder, abbr)
            if restored:
                sentences.append(restored)

        return sentences or [text.strip()]

    def chunk_document(self, doc: dict[str, Any]) -> list[DocumentChunk]:
        """Chunk a single document dictionary into a list of DocumentChunks."""
        doc_id = str(doc.get("record_id") or doc.get("id") or "")
        if not doc_id:
            raise ValueError("Document must possess a valid 'record_id' or 'id'.")

        domain = str(doc.get("domain") or "medical")
        title = str(doc.get("title") or "").strip()
        raw_text = str(doc.get("text") or doc.get("content") or doc.get("abstract") or "").strip()

        # Extract metadata
        source_name = str(doc.get("source_name") or "Unknown")
        source_url = str(doc.get("source_url") or "")
        source_dataset = str(doc.get("source_dataset") or domain)
        lic = str(doc.get("license") or "Undetermined")

        # Extract PMID
        pmid = doc.get("pmid")
        if not pmid and isinstance(doc.get("metadata"), dict):
            pmid = doc["metadata"].get("pmid")
        if not pmid and doc_id.startswith("pubmed:"):
            pmid = doc_id.replace("pubmed:", "")

        doc_metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}

        if not raw_text:
            return []

        total_tokens = self.count_tokens(raw_text)

        # Short documents remain a single chunk
        if total_tokens <= self.chunk_size:
            single = DocumentChunk(
                chunk_id=f"{doc_id}#c001",
                parent_doc_id=doc_id,
                chunk_index=1,
                total_chunks=1,
                domain=domain,
                title=title,
                content=raw_text,
                token_count=total_tokens,
                source_name=source_name,
                source_url=source_url,
                source_dataset=source_dataset,
                license=lic,
                pmid=str(pmid) if pmid else None,
                metadata=doc_metadata,
            )
            return [single]

        # Multi-sentence accumulation
        sentences = self.split_into_sentences(raw_text)
        chunk_texts: list[str] = []
        current_sentences: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)

            # If a single sentence exceeds chunk_size, split by sub-windows
            if sent_tokens > self.chunk_size:
                if current_sentences:
                    chunk_texts.append(" ".join(current_sentences).strip())
                    current_sentences = []
                    current_tokens = 0

                # Window splitting on huge single sentence
                words = sentence.split()
                step = max(1, int(self.chunk_size * 0.75))
                for w_start in range(0, len(words), step):
                    sub_sent = " ".join(words[w_start : w_start + self.chunk_size])
                    if sub_sent.strip():
                        chunk_texts.append(sub_sent.strip())
                continue

            if current_tokens + sent_tokens > self.chunk_size and current_sentences:
                chunk_texts.append(" ".join(current_sentences).strip())

                # Overlap logic: keep trailing sentences whose sum tokens <= chunk_overlap
                overlap_sentences: list[str] = []
                overlap_tokens = 0
                for s in reversed(current_sentences):
                    t_count = self.count_tokens(s)
                    if overlap_tokens + t_count <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += t_count
                    else:
                        break

                current_sentences = list(overlap_sentences)
                current_tokens = overlap_tokens

            current_sentences.append(sentence)
            current_tokens += sent_tokens

        if current_sentences:
            chunk_texts.append(" ".join(current_sentences).strip())

        # Construct final DocumentChunk objects
        total_chunks = len(chunk_texts)
        chunks: list[DocumentChunk] = []
        for idx, text_block in enumerate(chunk_texts, start=1):
            chunk = DocumentChunk(
                chunk_id=f"{doc_id}#c{idx:03d}",
                parent_doc_id=doc_id,
                chunk_index=idx,
                total_chunks=total_chunks,
                domain=domain,
                title=title,
                content=text_block,
                token_count=self.count_tokens(text_block),
                source_name=source_name,
                source_url=source_url,
                source_dataset=source_dataset,
                license=lic,
                pmid=str(pmid) if pmid else None,
                metadata=doc_metadata,
            )
            chunks.append(chunk)

        return chunks


def chunk_corpus_file(
    input_file: Path | str,
    output_file: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    tokenizer_name: str = DEFAULT_TOKENIZER_MODEL,
) -> dict[str, Any]:
    """Process a JSONL document corpus into token-bounded chunks with deduplication.

    Args:
        input_file: Path to processed documents JSONL.
        output_file: Path where chunk JSONL will be saved.
        chunk_size: Target token size per chunk.
        chunk_overlap: Overlap token size.
        tokenizer_name: Hugging Face model tokenizer name.

    Returns:
        Summary statistics dictionary.
    """
    in_path = Path(input_file).resolve()
    out_path = Path(output_file).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input corpus not found: {in_path}")

    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer_name=tokenizer_name,
    )

    seen_ids: set[str] = set()
    seen_content_hashes: set[str] = set()

    total_scanned = 0
    unique_docs = 0
    total_chunks = 0
    total_tokens = 0

    with in_path.open("r", encoding="utf-8") as in_f, out_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for line in in_f:
            line_str = line.strip()
            if not line_str:
                continue
            total_scanned += 1
            doc = json.loads(line_str)
            doc_id = str(doc.get("record_id") or doc.get("id") or "")
            text = str(doc.get("text") or doc.get("content") or doc.get("abstract") or "").strip()

            if not doc_id or not text:
                continue

            # Deduplication by stable record ID and exact normalized content hash
            content_hash = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
            if doc_id in seen_ids or content_hash in seen_content_hashes:
                continue

            seen_ids.add(doc_id)
            seen_content_hashes.add(content_hash)
            unique_docs += 1

            doc_chunks = chunker.chunk_document(doc)
            for c in doc_chunks:
                total_chunks += 1
                total_tokens += c.token_count
                out_f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    avg_tokens = round(total_tokens / total_chunks, 1) if total_chunks else 0.0

    app_logger.info(
        "Corpus chunking complete | In: {inp} | Unique docs: {docs} | Chunks: {chunks} | Avg tokens: {avg}",
        inp=in_path.name,
        docs=unique_docs,
        chunks=total_chunks,
        avg=avg_tokens,
    )

    return {
        "input_file": str(in_path),
        "output_file": str(out_path),
        "total_scanned_documents": total_scanned,
        "unique_valid_documents": unique_docs,
        "duplicate_documents_skipped": total_scanned - unique_docs,
        "total_chunks_generated": total_chunks,
        "average_tokens_per_chunk": avg_tokens,
        "chunk_size_configured": chunk_size,
        "chunk_overlap_configured": chunk_overlap,
        "tokenizer_used": chunker.tokenizer_name,
    }
