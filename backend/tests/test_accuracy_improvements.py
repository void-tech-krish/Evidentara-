"""Unit tests covering Steps 1-4 accuracy improvements across ingestion, retrieval, metrics, and verification."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from app.evaluation.answer_metrics import calculate_citation_metrics, extract_cited_tags
from app.ingestion.corpus_quality import (
    clean_markup_and_whitespace,
    compute_document_quality,
    is_question_echo_record,
    is_repetitive_boilerplate_chunk,
    is_url_or_crossref_stub,
)
from app.pipelines.biomedical_pipeline import BiomedicalPipeline
from app.retrieval.comparative import is_stub_link_chunk
from app.retrieval.query_understanding import (
    analyze_query,
    decompose_multipart_query,
    expand_medical_query_terms,
)
from app.verification.claim_extractor import ClaimExtractor


class TestCorpusQualityChecks:
    """Validate Step 1 corpus quality rules for stubs, echoes, markup, and boilerplate."""

    def test_detects_http_www_and_pdq_stubs(self):
        assert is_url_or_crossref_stub("For more information visit www.cancer.gov/types.") is True
        assert is_url_or_crossref_stub("More detailed information is available at https://medlineplus.gov/heart.") is True
        assert is_url_or_crossref_stub("See the PDQ summary about breast cancer treatment for more information.") is True

    def test_preserves_substantive_clinical_text_with_url(self):
        clinical_text = (
            "Heart failure is a chronic clinical syndrome in which the heart cannot pump sufficient blood "
            "to meet systemic metabolic needs, often presenting with dyspnea, peripheral edema, and fatigue "
            "requiring guideline-directed medical therapy; see https://nih.gov/heart-failure for full tables."
        )
        assert is_url_or_crossref_stub(clinical_text) is False

    def test_detects_question_echo_records(self):
        assert is_question_echo_record("Asthma: What causes asthma?", "What causes asthma?") is True
        assert is_question_echo_record("Asthma: What causes asthma?", "Asthma is caused by airway inflammation.") is False

    def test_detects_repetitive_gard_boilerplate_chunks(self):
        footer = "Much of this information comes from Orphanet, a European rare disease database."
        assert is_repetitive_boilerplate_chunk(footer, duplicate_count=10) is True
        assert is_repetitive_boilerplate_chunk(footer, duplicate_count=2) is False
        assert is_repetitive_boilerplate_chunk("Normal disease content here.", duplicate_count=20) is False

    def test_score_document_quality_penalties_and_clean_markup(self):
        dirty = "<p>Heart&nbsp;failure   occurs\x00 frequently.</p>"
        assert clean_markup_and_whitespace(dirty) == "Heart failure occurs frequently."

        good_doc: dict[str, Any] = {
            "text": "Acute myocardial infarction requires rapid reperfusion and antiplatelet management in adults.",
            "title": "Myocardial Infarction Overview",
            "source_url": "https://medlineplus.gov/heartattack.html",
            "license": "CC BY 4.0",
            "domain": "medical",
            "section": "treatment",
        }
        score_good, flags_good = compute_document_quality(good_doc, expected_domain="medical")
        assert score_good == 1.0
        assert flags_good == []

        stub_doc = {**good_doc, "text": "Visit www.example.org for details."}
        score_bad, flags_bad = compute_document_quality(stub_doc, expected_domain="medical")
        assert "url_only_referral_stub" in flags_bad
        assert score_bad < 0.5


class TestQueryUnderstandingAndComparative:
    """Validate Step 2 non-destructive abbreviation/synonym expansion and decomposition."""

    def test_expands_clinical_and_biomedical_abbreviations_without_mutating_original(self):
        analysis = analyze_query("Compare HF vs SCA and TP53 signaling")
        assert analysis.original_query == "Compare HF vs SCA and TP53 signaling"
        assert "heart failure" in analysis.expanded_query.lower()
        assert "sudden cardiac arrest" in analysis.expanded_query.lower()
        assert "p53" in analysis.expanded_query.lower()

        expanded_t1, matched_t1 = expand_medical_query_terms("T1DM management")
        assert "type 1 diabetes" in expanded_t1.lower()
        assert "type 1 diabetes" in matched_t1

    def test_decomposes_multipart_clinical_query(self):
        is_multi, subs = decompose_multipart_query("What are the symptoms and treatments of pulmonary hypertension?")
        assert is_multi is True
        assert any("symptoms" in s.lower() for s in subs)
        assert any("treatments" in s.lower() for s in subs)

    def test_is_stub_link_chunk_covers_www_and_pdq(self):
        assert is_stub_link_chunk("More details available at www.nlm.nih.gov/medlineplus.") is True
        assert is_stub_link_chunk("See the PDQ summary about leukemia for more information.") is True

    def test_biomedical_pipeline_uses_comparative_decomposition(self):
        mock_pipeline = BiomedicalPipeline.__new__(BiomedicalPipeline)
        mock_pipeline.domain = "biomedical"

        called_queries: list[str] = []

        def fake_retrieve(query: str, method: str = "hybrid", top_k: int = 20):
            called_queries.append(query)
            idx = len(called_queries)
            if "mdm2" in query.lower():
                return [
                    {
                        "chunk_id": f"c_mdm2_{idx}",
                        "parent_doc_id": f"d_mdm2_{idx}",
                        "title": "MDM2 pathway",
                        "snippet": "MDM2 ubiquitinates TP53 to promote proteasomal degradation.",
                        "score": 0.9,
                        "source_url": "https://pubmed.ncbi.nlm.nih.gov/102/",
                        "domain": "biomedical",
                        "pmid": "102",
                    }
                ]
            return [
                {
                    "chunk_id": f"c_tp53_{idx}",
                    "parent_doc_id": f"d_tp53_{idx}",
                    "title": "TP53 pathway",
                    "snippet": "TP53 acts as a tumor suppressor transcription factor in apoptosis.",
                    "score": 0.9,
                    "source_url": "https://pubmed.ncbi.nlm.nih.gov/101/",
                    "domain": "biomedical",
                    "pmid": "101",
                }
            ]

        def fake_rerank(query: str, candidates: list[dict[str, Any]], top_k: int = 10, device: str = "cpu"):
            return [dict(c, reranker_score=0.95) for c in candidates[:top_k]]

        mock_pipeline.retrieve = fake_retrieve  # type: ignore[method-assign]
        with patch("app.retrieval.reranker.rerank_biomedical", side_effect=fake_rerank):
            result = mock_pipeline.retrieve_and_rerank("Compare TP53 versus MDM2 in apoptosis", rerank_top_k=4)

        assert len(result) >= 2
        joined_titles = " ".join(c["title"].lower() for c in result)
        assert "tp53" in joined_titles
        assert "mdm2" in joined_titles
        assert any("tp53" in q.lower() for q in called_queries)
        assert any("mdm2" in q.lower() for q in called_queries)


class TestAnswerMetricsAndClaimExtraction:
    """Validate Step 4 citation parsing and clinical/biomedical sentence boundary fixes."""

    def test_extract_cited_tags_supports_comma_and_grouped_brackets(self):
        text = "Heart failure weakens pumping [S1, S2]. Cardiac arrest is electrical [S3]."
        tags = extract_cited_tags(text)
        assert tags == ["[S1]", "[S2]", "[S3]"]

        metrics = calculate_citation_metrics(text, ["[S1]", "[S2]", "[S3]", "[S4]"])
        assert metrics["citation_precision"] == 1.0
        assert metrics["invalid_tags"] == []

    def test_claim_extractor_handles_et_al_numbered_lists_and_markdown_bullets(self):
        extractor = ClaimExtractor()
        answer = (
            "**Clinical Summary:**\n"
            "1. In Smith et al. (2024), patients receiving p.o. beta-blockers showed lower mortality [S1].\n"
            "- Intravenous i.v. epinephrine is indicated during pulseless ventricular tachycardia [S2]."
        )
        claims = extractor.extract_claims(answer)
        texts = [c.claim_text for c in claims]
        assert len(texts) == 2
        assert "et al." in texts[0]
        assert not any(t.strip() == "1." for t in texts)
        assert claims[0].source_ids == ["[S1]"]
        assert claims[1].source_ids == ["[S2]"]
