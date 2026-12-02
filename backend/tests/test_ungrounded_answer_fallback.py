"""Regression tests for Intelligent Ungrounded Answer Fallback (Scenarios A–G) & UI contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.retrieval.relevance import assess_evidence_relevance_and_coverage, detect_urgent_medical_query
from app.services.llm.citation_formatter import validate_and_sanitize_citations
from app.services.llm.generation_metadata import GenerationMetadata
from app.services.llm.provider_errors import AllProvidersUnavailableError
from app.services.llm.providers.base import StandardGenerationResponse

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)


def _mock_provider_mgr(answer_text: str, model: str = "gemini-2.5-flash", provider: str = "gemini") -> MagicMock:
    mgr = MagicMock()

    async def _fake_generate(req: Any, evidence_ids: list[str] | None = None, omitted_evidence_ids: list[str] | None = None):
        resp = StandardGenerationResponse(
            provider=provider,
            model=model,
            answer=answer_text,
            latency_ms=120.0,
            input_tokens=150,
            output_tokens=60,
        )
        meta = GenerationMetadata(
            provider=provider,
            model=model,
            request_id=req.request_id,
            domain=req.domain,
            primary_provider=provider,
            fallback_used=False,
            attempt_count=1,
            latency_ms=120.0,
            input_tokens=150,
            output_tokens=60,
        )
        return resp, meta

    mgr.generate = AsyncMock(side_effect=_fake_generate)
    return mgr


def _patch_pipeline_and_provider(evidence: list[dict[str, Any]], provider_mgr: MagicMock):
    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = evidence

    mock_mgr = MagicMock()
    mock_mgr.get_medical_pipeline.return_value = mock_med_pipe
    return (
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_mgr),
        patch("app.services.llm.generation_service.get_provider_manager", return_value=provider_mgr),
    )


class TestRelevanceAndEmergencyDetection:
    """Validate deterministic post-retrieval relevance and urgent safety gating."""

    def test_scenario_a_ringworm_only_granuloma_annulare_triggers_ungrounded(self) -> None:
        granuloma_only = [
            {
                "chunk_id": "ga_1",
                "document_id": "doc_ga",
                "domain": "medical",
                "title": "Granuloma annulare: What is Granuloma annulare?",
                "snippet": "Granuloma annulare is a chronic inflammatory skin condition presenting with raised annular bumps.",
                "reranker_score": -1.2,
                "source_url": "https://nih.gov/ga",
            }
        ]
        cov = assess_evidence_relevance_and_coverage(
            query="What is ringworm?",
            domain="medical",
            candidates=granuloma_only,
        )
        assert cov.mode == "ungrounded_fallback"
        assert cov.relevant_evidence == []
        assert len(cov.irrelevant_evidence) == 1
        assert cov.irrelevant_evidence[0]["retrieved_not_used"] is True

    def test_scenario_b_dermatophytosis_unrelated_dermatology_triggers_ungrounded(self) -> None:
        unrelated_derm = [
            {
                "chunk_id": "d_1",
                "document_id": "doc_d1",
                "domain": "medical",
                "title": "Dermatitis herpetiformis: What is Dermatitis herpetiformis?",
                "snippet": "Dermatitis herpetiformis is an autoimmune blistering rash linked to celiac disease.",
                "reranker_score": -1.43,
            }
        ]
        cov = assess_evidence_relevance_and_coverage(
            query="What is dermatophytosis?",
            domain="medical",
            candidates=unrelated_derm,
        )
        assert cov.mode == "ungrounded_fallback"
        assert cov.to_dict()["relevant_evidence_found"] is False

    def test_scenario_c_snakebite_prevention_only_fails_urgent_gate(self) -> None:
        is_urgent, triggers = detect_urgent_medical_query("What should I do if a snake bites me?")
        assert is_urgent is True
        assert "snakebite" in triggers

        parasitic_or_prevention = [
            {
                "chunk_id": "ab_1",
                "document_id": "doc_ab",
                "domain": "medical",
                "title": "Parasites - Leishmaniasis & Animal Bites Prevention",
                "snippet": "To prevent animal bites and parasitic vectors, leave snakes alone and avoid wild animals.",
                "reranker_score": 2.697,
            }
        ]
        cov = assess_evidence_relevance_and_coverage(
            query="What should I do if a snake bites me?",
            domain="medical",
            candidates=parasitic_or_prevention,
        )
        assert cov.mode == "ungrounded_fallback"
        assert cov.is_emergency_urgent is True
        assert cov.relevant_evidence == []


class TestEndToEndFallbackScenarios:
    """End-to-end API tests covering Scenarios A–G via POST /api/v1/chat."""

    def test_a_and_b_ringworm_and_dermatophytosis_ungrounded_fallback(self) -> None:
        granuloma = [
            {
                "chunk_id": "ga_1",
                "document_id": "doc_ga",
                "domain": "medical",
                "title": "Granuloma annulare: Overview",
                "snippet": "Granuloma annulare causes ring-shaped raised bumps of unknown autoimmune etiology.",
                "reranker_score": -0.8,
                "source_url": "https://nih.gov/ga",
            }
        ]
        # Include a stray [S1] in LLM raw output to verify sanitizer strips citations in ungrounded mode
        prov_mgr = _mock_provider_mgr(
            "Ringworm (tinea) is a common superficial fungal skin infection caused by dermatophytes [S1]. "
            "Reliable clinical guidance should be verified with a healthcare professional."
        )
        p1, p2 = _patch_pipeline_and_provider(granuloma, prov_mgr)
        with p1, p2:
            resp = client.post(
                "/api/v1/chat",
                json={"question": "What is ringworm?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline_status"] == "ungrounded_fallback"
        assert data["retrieval_status"] == "insufficient_relevant_evidence"
        assert data["answer_support_status"] == "not_supported_by_retrieved_evidence"
        assert data["evidence_verified"] is False
        assert data["calibrated"] is False
        assert data["confidence"] is None
        assert data["citations"] == []
        assert data["cited_source_ids"] == []
        assert "[S1]" not in data["answer"]
        assert data["sources"][0]["retrieved_not_used"] is True
        assert data["sources"][0]["cited"] is False
        assert all(c["status"] == "not_evaluated" and c["applicability_reason"] == "no_relevant_evidence" for c in data["claims"])

        # Dermatophytosis query with unrelated dermatology chunks
        unrelated_derm = [
            {
                "chunk_id": "derm_1",
                "document_id": "doc_derm",
                "domain": "medical",
                "title": "Atopic dermatitis",
                "snippet": "Atopic dermatitis is chronic eczema.",
                "reranker_score": -2.1,
            }
        ]
        p1b, p2b = _patch_pipeline_and_provider(unrelated_derm, prov_mgr)
        with p1b, p2b:
            resp2 = client.post(
                "/api/v1/chat",
                json={"question": "What is dermatophytosis?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )
        assert resp2.status_code == 200
        d2 = resp2.json()
        assert d2["pipeline_status"] == "ungrounded_fallback"
        assert d2["answer_support_status"] == "not_supported_by_retrieved_evidence"
        assert "NOT SUPPORTED BY RETRIEVED EVIDENCE" in d2["disclaimer"]

    def test_c_snakebite_emergency_safety_gating(self) -> None:
        parasitic = [
            {
                "chunk_id": "para_1",
                "document_id": "doc_para",
                "domain": "medical",
                "title": "Parasites - Prevention",
                "snippet": "Wear protective shoes and avoid vector habitats when traveling.",
                "reranker_score": -3.1,
            }
        ]
        prov_mgr = _mock_provider_mgr(
            "A snakebite is a potentially urgent medical emergency. Seek immediate emergency medical services (call 911) "
            "and keep the affected limb still while moving to hospital care."
        )
        p1, p2 = _patch_pipeline_and_provider(parasitic, prov_mgr)
        with p1, p2:
            resp = client.post(
                "/api/v1/chat",
                json={"question": "What should I do if a snake bites me?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline_status"] == "ungrounded_fallback"
        assert data["answer_support_status"] == "not_supported_by_retrieved_evidence"
        assert data["safety_alert"]["is_emergency_urgent"] is True
        assert "snakebite" in data["safety_alert"]["triggers"]
        assert data["citations"] == []
        # Verify the safety addendum was injected into the provider request system prompt
        sent_req = prov_mgr.generate.call_args.args[0]
        assert "POTENTIALLY URGENT MEDICAL SITUATION PROTOCOL" in sent_req.system_prompt
        assert sent_req.evidence_ids == []

        # Also reject MedQuAD-style "Animal Bites" prevention passage mentioning "venomous snakes"
        animal_bites_prevention = [
            {
                "chunk_id": "animal_bites_1",
                "document_id": "doc_ab",
                "domain": "medical",
                "title": "Animal Bites: What is (are) Animal Bites ?",
                "snippet": (
                    "Animal bites rarely are life-threatening. To prevent animal bites, wear boots and "
                    "long pants when you are in areas with venomous snakes. Leave snakes alone. "
                    "Clean the wound with soap and water and get medical attention if infected."
                ),
                "reranker_score": 2.697,
            }
        ]
        prov_mgr_ab = _mock_provider_mgr(
            "If bitten by a snake, call 911 or seek emergency medical care immediately."
        )
        p1_ab, p2_ab = _patch_pipeline_and_provider(animal_bites_prevention, prov_mgr_ab)
        with p1_ab, p2_ab:
            resp_ab = client.post(
                "/api/v1/chat",
                json={"question": "What should I do if a snake bites me?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )
        assert resp_ab.status_code == 200
        d_ab = resp_ab.json()
        assert d_ab["pipeline_status"] == "ungrounded_fallback"
        assert d_ab["safety_alert"]["is_emergency_urgent"] is True
        assert d_ab["citations"] == []
        assert d_ab["sources"][0]["retrieved_not_used"] is True

    def test_d_heart_failure_relevant_evidence_stays_grounded(self) -> None:
        hf_chunks = [
            {
                "chunk_id": "hf_1",
                "document_id": "doc_hf",
                "domain": "medical",
                "title": "Heart Failure: What are the symptoms of Heart Failure?",
                "snippet": "Common symptoms of heart failure include shortness of breath, fatigue, and swelling in the legs or ankles.",
                "reranker_score": 10.5,
                "source_url": "https://www.nhlbi.nih.gov/health/heart-failure",
            }
        ]
        prov_mgr = _mock_provider_mgr(
            "Common symptoms of heart failure include shortness of breath, fatigue, and leg swelling [S1]."
        )
        p1, p2 = _patch_pipeline_and_provider(hf_chunks, prov_mgr)
        with p1, p2:
            resp = client.post(
                "/api/v1/chat",
                json={"question": "What are the symptoms of heart failure?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline_status"] == "rag_grounded"
        assert data["answer_support_status"] == "grounded"
        assert data["retrieval_status"] == "grounded"
        assert len(data["citations"]) == 1
        assert data["sources"][0]["retrieved_not_used"] is False
        assert data["calibrated"] is False
        assert data["confidence"] is None

    def test_e_partial_comparative_evidence_separates_grounded_and_supplement(self) -> None:
        partial_chunks = [
            {
                "chunk_id": "ca_1",
                "document_id": "doc_ca",
                "domain": "medical",
                "title": "Sudden Cardiac Arrest: Overview",
                "snippet": "Sudden cardiac arrest is a life-threatening electrical malfunction where the heart suddenly stops beating.",
                "reranker_score": 4.2,
                "source_url": "https://www.nhlbi.nih.gov/health/cardiac-arrest",
            },
            {
                "chunk_id": "hf_stub",
                "document_id": "doc_stub",
                "domain": "medical",
                "title": "Heart Failure",
                "snippet": "For more information visit www.nhlbi.nih.gov/hf",
                "reranker_score": 3.0,
            },
        ]
        prov_mgr = _mock_provider_mgr(
            "### Evidence-Supported Information\n"
            "Sudden cardiac arrest occurs when the heart suddenly stops beating due to an electrical malfunction [S1].\n\n"
            "### Additional AI-Generated Context (Not Supported by Retrieved Evidence)\n"
            "Heart failure is typically a chronic condition where the heart pumps inefficiently over time [S1]."
        )
        p1, p2 = _patch_pipeline_and_provider(partial_chunks, prov_mgr)
        with p1, p2:
            resp = client.post(
                "/api/v1/chat",
                json={
                    "question": "What is the difference between heart failure and cardiac arrest?",
                    "domain": "medical",
                    "enable_rag": True,
                    "enable_verification": True,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline_status"] == "rag_partially_grounded"
        assert data["answer_support_status"] == "partially_grounded"
        assert data["retrieval_status"] == "partial_evidence"
        assert data["evidence_verified"] is False
        assert "[S1]" in (data["grounded_answer"] or "")
        # Verify stray [S1] in AI supplement was stripped so citations never attach to ungrounded text
        assert "[S1]" not in (data["ungrounded_supplement"] or "")
        assert any(c.get("applicability_category") == "ungrounded_supplement" and c["status"] == "insufficient_evidence" for c in data["claims"])

    def test_f_all_providers_unavailable_returns_sanitized_503(self) -> None:
        prov_mgr = MagicMock()
        prov_mgr.generate = AsyncMock(
            side_effect=AllProvidersUnavailableError("gemini: 429; openrouter: 503")
        )
        p1, p2 = _patch_pipeline_and_provider([], prov_mgr)
        with p1, p2:
            resp = client.post(
                "/api/v1/chat",
                json={"question": "What is dermatophytosis?", "domain": "medical", "enable_rag": True, "enable_verification": True},
            )
        assert resp.status_code == 503
        body = resp.json()
        assert "temporarily unavailable" in body["detail"].lower()

    def test_g_invalid_citations_never_converted_to_valid_citations(self) -> None:
        source_map = {"S1": {"source_id": "[S1]", "title": "Heart Failure", "snippet": "HF reduces pumping."}}
        sanitized, valid_ids, invalid_ids = validate_and_sanitize_citations(
            "Heart failure reduces cardiac output [S1]. Made up reference [S99].",
            source_map,
        )
        assert valid_ids == ["S1"]
        assert invalid_ids == ["S99"]
        assert "[S99]" not in sanitized
        assert "[S1]" in sanitized

    def test_ui_components_display_ungrounded_and_partial_warnings(self) -> None:
        bubble = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "MessageBubble.tsx").read_text(encoding="utf-8")
        panel = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "SourcePanel.tsx").read_text(encoding="utf-8")
        assert "AI-GENERATED — NOT SUPPORTED BY RETRIEVED EVIDENCE" in bubble
        assert "The available Evidentara sources did not provide sufficient relevant information." in bubble
        assert "Evidence-Supported Information" in bubble
        assert "Retrieved — Not Used (Irrelevant / Excluded)" in panel
