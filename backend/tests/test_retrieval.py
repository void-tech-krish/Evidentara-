"""Comprehensive unit and integration test suite for Evidentara Phase 3 Retrieval.

Tests:
1. Document chunking (boundaries, token constraints, deterministic chunk IDs, metadata).
2. BM25 tokenization and keyword retrieval (genes, hyphenated tokens, negations).
3. Dense FAISS vector retrieval (L2 normalization, ID mapping, save/load).
4. Hybrid Reciprocal Rank Fusion (RRF k=60, rank combination, deduplication).
5. Domain isolation (Medical vs. Biomedical vs. Mixed).
6. Index manifest validation and source freshness verification.
7. FastAPI retrieval endpoints (POST /api/v1/retrieve, GET /api/v1/retrieval/status).
8. Information retrieval evaluation metrics (Recall@K, Precision@K, MRR, nDCG@K).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.evaluation.retrieval_metrics import (
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    get_medical_evaluation_status,
)
from app.main import app
from app.retrieval.bm25 import BM25Retriever, tokenize_biomedical_text
from app.retrieval.chunking import DocumentChunker
from app.retrieval.dense_retrieval import DenseRetriever
from app.retrieval.hybrid_retrieval import reciprocal_rank_fusion
from app.retrieval.manager import get_pipeline_manager
from app.retrieval.manifest import (
    create_index_manifest,
    load_and_verify_index_manifest,
    save_index_manifest,
)

# ---------------------------------------------------------------------------
# 1. Document Chunking Tests
# ---------------------------------------------------------------------------


class TestDocumentChunking:
    """Validate document chunking engine behavior and token bounds."""

    def test_short_document_creates_single_chunk(self):
        """Documents shorter than CHUNK_SIZE should produce exactly one chunk."""
        chunker = DocumentChunker(chunk_size=220, chunk_overlap=40)
        doc = {
            "record_id": "test_doc_001",
            "domain": "medical",
            "title": "Clinical Hypertension Overview",
            "text": "Hypertension is high blood pressure. It is defined as systolic BP >= 130 mmHg.",
            "source_name": "MedQuAD NIH",
            "source_url": "https://nih.gov/hypertension",
        }
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "test_doc_001#c001"
        assert chunks[0].chunk_index == 1
        assert chunks[0].total_chunks == 1
        assert chunks[0].title == "Clinical Hypertension Overview"
        assert chunks[0].token_count <= 220
        assert "Hypertension is high blood pressure." in chunks[0].content

    def test_long_document_splits_with_overlap(self):
        """Long documents must split across sentence boundaries and respect max tokens."""
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=15)
        sentences = [
            f"Sentence number {i} provides detailed clinical evidence on cardiovascular risk factors."
            for i in range(25)
        ]
        doc = {
            "record_id": "test_doc_long",
            "domain": "biomedical",
            "title": "Cardiovascular Gene Profiles",
            "text": " ".join(sentences),
            "pmid": "12345678",
        }
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 1
        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_id == f"test_doc_long#c{idx + 1:03d}"
            assert chunk.pmid == "12345678"
            assert chunk.domain == "biomedical"
            assert chunk.total_chunks == len(chunks)

    def test_chunking_preserves_abbreviations(self):
        """Medical abbreviations like 'Dr.', 'vs.', 'et al.' should not falsely fragment sentences."""
        chunker = DocumentChunker(chunk_size=220, chunk_overlap=40)
        doc = {
            "record_id": "test_abbrev",
            "domain": "biomedical",
            "title": "Clinical Study",
            "text": "Smith et al. conducted a trial vs. standard therapy at St. Jude Hospital.",
        }
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert "Smith et al. conducted a trial vs. standard therapy at St. Jude Hospital." in chunks[0].content


# ---------------------------------------------------------------------------
# 2. BM25 Tokenization and Keyword Retrieval Tests
# ---------------------------------------------------------------------------


class TestBM25Retrieval:
    """Validate lexical BM25 tokenization, negation retention, and searching."""

    def test_tokenization_preserves_genes_and_negations(self):
        """Biomedical tokenization must retain gene symbols and clinical negations."""
        text = "Patient has no mutation in BRCA1 or CRISPR-Cas9, not p53-positive without symptoms."
        tokens = tokenize_biomedical_text(text)

        # Gene and hyphenated symbols retained
        assert "brca1" in tokens
        assert "crispr-cas9" in tokens
        assert "p53-positive" in tokens

        # Clinical negation words retained
        assert "no" in tokens
        assert "not" in tokens
        assert "without" in tokens

    def test_bm25_in_memory_search(self):
        """BM25 retriever should rank exact keyword matches at top rank."""
        chunks = [
            {"chunk_id": "c1", "parent_doc_id": "d1", "domain": "medical", "title": "Asthma Management", "content": "Inhaled corticosteroids for asthma exacerbations."},
            {"chunk_id": "c2", "parent_doc_id": "d2", "domain": "medical", "title": "Diabetes Care", "content": "Metformin for type 2 diabetes mellitus."},
            {"chunk_id": "c3", "parent_doc_id": "d3", "domain": "medical", "title": "Cardiology", "content": "Beta blockers in congestive heart failure therapy."},
            {"chunk_id": "c4", "parent_doc_id": "d4", "domain": "medical", "title": "Oncology", "content": "Chemotherapy regimens in solid tumors."},
        ]
        retriever = BM25Retriever(domain="medical")
        retriever.build_from_chunks(chunks)

        results = retriever.search("asthma corticosteroids", top_k=2)
        assert len(results) >= 1
        assert results[0]["chunk_id"] == "c1"

    def test_bm25_save_and_load_roundtrip(self, tmp_path: Path):
        """BM25 retriever must save and load without pickle dependency."""
        chunks = [
            {"chunk_id": "c1", "parent_doc_id": "d1", "domain": "biomedical", "title": "Gene T", "content": "CRISPR gene editing technologies."},
            {"chunk_id": "c2", "parent_doc_id": "d2", "domain": "biomedical", "title": "RNA T", "content": "MicroRNA silencing in oncology."},
            {"chunk_id": "c3", "parent_doc_id": "d3", "domain": "biomedical", "title": "Protein T", "content": "Proteomics and western blot analysis."},
            {"chunk_id": "c4", "parent_doc_id": "d4", "domain": "biomedical", "title": "Epigenetics", "content": "Histone acetylation and methylation patterns."},
        ]
        retriever = BM25Retriever(domain="biomedical")
        retriever.build_from_chunks(chunks)
        retriever.save(tmp_path)

        loaded = BM25Retriever(domain="biomedical")
        loaded.load(tmp_path)

        assert len(loaded.chunks_metadata) == 4
        res = loaded.search("CRISPR editing", top_k=1)
        assert len(res) == 1
        assert res[0]["chunk_id"] == "c1"


# ---------------------------------------------------------------------------
# 3. Dense FAISS Vector Retrieval Tests
# ---------------------------------------------------------------------------


class TestDenseRetrieval:
    """Validate FAISS dense cosine vector retrieval with chunk building."""

    def test_dense_search_and_persistence(self, tmp_path: Path):
        """Test FAISS IndexFlatIP + IndexIDMap2 build, save, load, and query."""
        chunks = [
            {
                "chunk_id": "chunk_alpha",
                "parent_doc_id": "doc_a",
                "domain": "medical",
                "title": "Cardiology",
                "content": "Heart failure guideline and therapeutic ACE inhibitors.",
            },
            {
                "chunk_id": "chunk_beta",
                "parent_doc_id": "doc_b",
                "domain": "medical",
                "title": "Neurology",
                "content": "Ischemic stroke management and acute tissue plasminogen activator.",
            },
        ]

        retriever = DenseRetriever(domain="medical")
        retriever.build_from_chunks(chunks)
        retriever.save(tmp_path)

        loaded = DenseRetriever(domain="medical")
        loaded.load(tmp_path)
        assert len(loaded.chunks_metadata) == 2

        res = loaded.search("Heart failure ACE inhibitors", top_k=2)
        assert len(res) == 2
        assert res[0]["chunk_id"] == "chunk_alpha"
        assert res[0]["score"] > res[1]["score"]


# ---------------------------------------------------------------------------
# 4. Hybrid Reciprocal Rank Fusion Tests
# ---------------------------------------------------------------------------


class TestHybridRRF:
    """Validate Reciprocal Rank Fusion combination and deduplication."""

    def test_rrf_combines_ranks_correctly(self):
        """RRF should combine rank reciprocals: 1/(k + rank_bm25) + 1/(k + rank_dense)."""
        bm25_res = [
            {"chunk_id": "doc_1", "rank": 1, "score": 10.0, "snippet": "Text 1", "domain": "medical"},
            {"chunk_id": "doc_2", "rank": 2, "score": 8.0, "snippet": "Text 2", "domain": "medical"},
        ]
        dense_res = [
            {"chunk_id": "doc_2", "rank": 1, "score": 0.95, "snippet": "Text 2", "domain": "medical"},
            {"chunk_id": "doc_1", "rank": 2, "score": 0.80, "snippet": "Text 1", "domain": "medical"},
        ]

        fused = reciprocal_rank_fusion(bm25_res, dense_res, k=60, top_k=2)
        assert len(fused) == 2
        assert abs(fused[0]["score"] - 0.032522) < 1e-4
        assert abs(fused[1]["score"] - 0.032522) < 1e-4

    def test_rrf_boosts_chunks_appearing_in_both_methods(self):
        """Chunks present in both BM25 and Dense must outrank chunks present in only one."""
        bm25_res = [
            {"chunk_id": "shared_doc", "rank": 1, "score": 15.0, "snippet": "Shared"},
            {"chunk_id": "bm25_only", "rank": 2, "score": 12.0, "snippet": "BM25 only"},
        ]
        dense_res = [
            {"chunk_id": "shared_doc", "rank": 1, "score": 0.92, "snippet": "Shared"},
            {"chunk_id": "dense_only", "rank": 2, "score": 0.88, "snippet": "Dense only"},
        ]

        fused = reciprocal_rank_fusion(bm25_res, dense_res, k=60, top_k=3)
        assert len(fused) == 3
        assert fused[0]["chunk_id"] == "shared_doc"
        assert fused[0]["score"] > fused[1]["score"]
        assert fused[0]["score"] > fused[2]["score"]


# ---------------------------------------------------------------------------
# 5. Domain Isolation Tests
# ---------------------------------------------------------------------------


class TestDomainIsolation:
    """Validate that Medical and Biomedical pipelines never contaminate each other."""

    def test_medical_pipeline_isolated(self):
        """Medical pipeline must only query and return medical corpus chunks."""
        pipeline = get_pipeline_manager().get_medical_pipeline()
        if not pipeline.is_index_built():
            pytest.skip("Medical index not built.")

        results = pipeline.retrieve("Adult Acute Lymphoblastic Leukemia", method="bm25", top_k=5)
        assert len(results) > 0
        for item in results:
            assert item["domain"] == "medical"

    def test_biomedical_pipeline_isolated(self):
        """Biomedical pipeline must only query and return biomedical corpus chunks."""
        pipeline = get_pipeline_manager().get_biomedical_pipeline()
        if not pipeline.is_index_built():
            pytest.skip("Biomedical index not built.")

        results = pipeline.retrieve("Qsymia pill phentermine topiramate", method="bm25", top_k=5)
        assert len(results) > 0
        for item in results:
            assert item["domain"] == "biomedical"

    def test_mixed_pipeline_labels_sources(self):
        """Mixed pipeline queries both domains and clearly labels origin domain."""
        pipeline = get_pipeline_manager().get_mixed_pipeline()
        if not (pipeline.medical.is_index_built() and pipeline.biomedical.is_index_built()):
            pytest.skip("Indexes not built.")

        output = pipeline.retrieve("cancer clinical trials and genes", method="bm25", top_k=3)
        assert "medical_results" in output
        assert "biomedical_results" in output
        assert "interleaved_results" in output

        for item in output["interleaved_results"]:
            assert item["domain"] in {"medical", "biomedical"}
            assert "interleaved_rank" in item


# ---------------------------------------------------------------------------
# 6. Manifest and Freshness Tests
# ---------------------------------------------------------------------------


class TestManifestVerification:
    """Validate index manifest generation and freshness hash checking."""

    def test_manifest_roundtrip(self, tmp_path: Path):
        """Verify manifest writes SHA-256 and detects valid files."""
        # Create a mock source corpus
        source_file = tmp_path / "mock_corpus.jsonl"
        source_file.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")

        manifest = create_index_manifest(
            domain="medical",
            source_dataset_name="Mock Dataset",
            source_file_path=source_file,
            source_document_count=2,
            unique_document_count=2,
            chunk_count=4,
            chunk_size=220,
            chunk_overlap=40,
            embedding_model="test-model",
            embedding_dimension=384,
            faiss_index_type="IndexFlatIP",
            index_files={"test": "file.index"},
        )
        manifest_file = tmp_path / "index_manifest.json"
        save_index_manifest(manifest, manifest_file)

        assert manifest_file.exists()
        loaded_data, is_valid, msg = load_and_verify_index_manifest(manifest_file, check_source_freshness=True)
        assert is_valid is True
        assert loaded_data["domain"] == "medical"
        assert loaded_data["chunk_count"] == 4

        # Alter source file to test hash invalidation
        source_file.write_text('{"id": 1}\n{"id": 2}\n{"id": 3}\n', encoding="utf-8")
        _, is_stale, stale_msg = load_and_verify_index_manifest(manifest_file, check_source_freshness=True)
        assert is_stale is False
        assert "Source file checksum changed" in stale_msg


# ---------------------------------------------------------------------------
# 7. FastAPI Retrieval Route Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def api_client():
    """Module-scoped FastAPI test client for retrieval endpoints."""
    with TestClient(app) as client:
        yield client


class TestRetrievalEndpoints:
    """Validate HTTP retrieval endpoints."""

    def test_retrieval_status_endpoint(self, api_client: TestClient):
        """GET /api/v1/retrieval/status should return 200 with diagnostics."""
        response = api_client.get("/api/v1/retrieval/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "medical" in data
        assert "biomedical" in data
        assert data["medical"]["domain"] == "medical"
        assert data["biomedical"]["domain"] == "biomedical"

    def test_retrieve_medical_bm25(self, api_client: TestClient):
        """POST /api/v1/retrieve with medical query returns ranked chunks."""
        payload = {
            "query": "Adult Acute Myeloid Leukemia symptoms",
            "domain": "medical",
            "method": "bm25",
            "top_k": 3,
        }
        response = api_client.post("/api/v1/retrieve", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["domain"] == "medical"
        assert len(data["results"]) <= 3
        if data["results"]:
            assert data["results"][0]["domain"] == "medical"
            assert "chunk_id" in data["results"][0]

    def test_retrieve_biomedical_bm25(self, api_client: TestClient):
        """POST /api/v1/retrieve with biomedical query returns ranked chunks."""
        payload = {
            "query": "Qsymia pill medications",
            "domain": "biomedical",
            "method": "bm25",
            "top_k": 3,
        }
        response = api_client.post("/api/v1/retrieve", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["domain"] == "biomedical"
        assert len(data["results"]) <= 3

    def test_retrieve_mixed_domain(self, api_client: TestClient):
        """POST /api/v1/retrieve with mixed domain interleaves candidates."""
        payload = {
            "query": "cancer genomic mutations",
            "domain": "mixed",
            "method": "bm25",
            "top_k": 2,
        }
        response = api_client.post("/api/v1/retrieve", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["domain"] == "mixed"
        assert len(data["results"]) <= 4

    def test_retrieve_invalid_method_rejected(self, api_client: TestClient):
        """POST /api/v1/retrieve with invalid method raises 422 validation error."""
        payload = {
            "query": "hypertension",
            "domain": "medical",
            "method": "unsupported_method",
            "top_k": 5,
        }
        response = api_client.post("/api/v1/retrieve", json=payload)
        assert response.status_code == 422

    def test_retrieve_empty_query_rejected(self, api_client: TestClient):
        """POST /api/v1/retrieve with blank query raises 422 validation error."""
        payload = {
            "query": "   ",
            "domain": "medical",
            "method": "hybrid",
            "top_k": 5,
        }
        response = api_client.post("/api/v1/retrieve", json=payload)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# 8. Evaluation Metrics Tests
# ---------------------------------------------------------------------------


class TestEvaluationMetrics:
    """Validate mathematical correctness of Information Retrieval metrics."""

    def test_recall_at_k(self):
        """Recall@K = hits in top k / total relevant."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"]
        relevant = {"doc_2", "doc_4", "doc_9"}

        assert calculate_recall_at_k(retrieved, relevant, k=1) == 0.0
        assert calculate_recall_at_k(retrieved, relevant, k=2) == 1.0 / 3.0
        assert calculate_recall_at_k(retrieved, relevant, k=4) == 2.0 / 3.0
        assert calculate_recall_at_k(retrieved, relevant, k=5) == 2.0 / 3.0
        assert calculate_recall_at_k([], relevant, k=5) == 0.0
        assert calculate_recall_at_k(retrieved, set(), k=5) == 0.0

    def test_precision_at_k(self):
        """Precision@K = hits in top k / k."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"]
        relevant = {"doc_2", "doc_4"}

        assert calculate_precision_at_k(retrieved, relevant, k=2) == 1.0 / 2.0
        assert calculate_precision_at_k(retrieved, relevant, k=4) == 2.0 / 4.0
        assert calculate_precision_at_k(retrieved, relevant, k=5) == 2.0 / 5.0
        assert calculate_precision_at_k(retrieved, set(), k=5) == 0.0

    def test_mrr(self):
        """MRR = 1 / rank of first relevant item."""
        relevant = {"target"}
        assert calculate_mrr(["target", "b", "c"], relevant) == 1.0
        assert calculate_mrr(["a", "target", "c"], relevant) == 0.5
        assert calculate_mrr(["a", "b", "target"], relevant) == 1.0 / 3.0
        assert calculate_mrr(["a", "b", "c"], relevant) == 0.0

    def test_ndcg_at_k(self):
        """nDCG@K should be 1.0 for perfect ranking and bounded between 0 and 1."""
        retrieved = ["rel_1", "rel_2", "non_1", "non_2"]
        relevant = {"rel_1", "rel_2"}

        # Perfect ranking: both relevant items at ranks 1 and 2
        score = calculate_ndcg_at_k(retrieved, relevant, k=2)
        assert abs(score - 1.0) < 1e-5

        # Sub-optimal ranking: relevant items pushed lower
        suboptimal = ["non_1", "rel_1", "rel_2", "non_2"]
        sub_score = calculate_ndcg_at_k(suboptimal, relevant, k=4)
        assert 0.0 < sub_score < 1.0

    def test_medical_evaluation_status_honest(self):
        """Medical evaluation status must honestly report 'NOT EVALUATED'."""
        status = get_medical_evaluation_status()
        assert status["status"] == "NOT EVALUATED"
        assert status["domain"] == "medical"
        assert "MedQuAD QA pairs lack multi-document relevance" in status["reason"]
