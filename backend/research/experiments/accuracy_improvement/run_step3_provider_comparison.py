"""Step 3: Prompt Versioning and Controlled Live Multi-Provider Answer Comparison.

Compares:
1. Prompt v1.0.0 vs Prompt v2.0.0 on the primary provider (gemini).
2. All configured external LLM providers under identical:
   - Questions (4 non-sensitive evaluation queries: comparative clinical, multi-part clinical,
     biomedical mechanistic, and an unrelated-evidence abstention trap)
   - Retrieved v2_clean evidence passages and exact Source IDs ([S1]..[S5])
   - System prompts (Prompt v2.0.0) and output constraints (temperature=0.2, max_tokens=1024)

Runs local VerificationEngine (ModernBERT-MedNLI & BioNLI-BiomedBERT) without changing NLI logic.
Never logs or prints credentials.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[3]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.evaluation.answer_metrics import calculate_citation_metrics  # noqa: E402
from app.pipelines.biomedical_pipeline import BiomedicalPipeline  # noqa: E402
from app.pipelines.medical_pipeline import MedicalPipeline  # noqa: E402
from app.services.llm.citation_formatter import (  # noqa: E402
    build_structured_sources,
    prepare_evidence_context,
    validate_and_sanitize_citations,
)
from app.services.llm.generation_service import (  # noqa: E402
    BIOMEDICAL_RAG_SYSTEM_PROMPT,
    MEDICAL_RAG_SYSTEM_PROMPT,
    MIXED_RAG_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_grounded_user_prompt,
    get_grounded_system_prompt,
)
from app.services.llm.provider_config import collect_secrets_for_redaction, get_provider_runtime_config  # noqa: E402
from app.services.llm.provider_errors import sanitize_error_text  # noqa: E402
from app.services.llm.provider_registry import ProviderRegistry  # noqa: E402
from app.services.llm.providers.base import StandardGenerationRequest  # noqa: E402
from app.verification.evidence_meta import is_evidence_meta_statement  # noqa: E402
from app.verification.verification_engine import VerificationEngine  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent

V1_USER_PROMPT_TEMPLATE = (
    "EVIDENCE PASSAGES:\n{formatted_context}\n\n"
    "QUESTION:\n{question}\n\n"
    "INSTRUCTIONS:\n"
    "Answer the question using ONLY the evidence passages above. "
    "Cite supporting evidence using the supplied [S1], [S2] tags directly inside every factual sentence."
)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _evaluate_generated_answer(
    *,
    answer_raw: str,
    source_map: dict[str, dict[str, Any]],
    domain: str,
    expected_terms: list[str],
    is_abstention_trap: bool,
    verifier: VerificationEngine,
) -> dict[str, Any]:
    sanitized, valid_ids, invalid_ids = validate_and_sanitize_citations(answer_raw, source_map)
    avail_tags = [f"[{sid}]" for sid in source_map]
    cite_metrics = calculate_citation_metrics(answer_raw, avail_tags)

    all_sources = build_structured_sources(list(source_map.keys()), source_map)
    v_res = verifier.verify_answer_claims(answer=sanitized, domain=domain, sources=all_sources)

    factual_claims = [c for c in v_res.claims if c.applicability_category != "evidence_meta"]
    cited_factual = [c for c in factual_claims if c.source_ids]
    uncited_factual = [c for c in factual_claims if not c.source_ids]
    supported_factual = [
        c for c in factual_claims if c.status.value == "supported" or str(c.label).upper() == "CONSISTENT"
    ]
    contradicted_factual = [
        c for c in factual_claims if c.status.value == "contradicted" or str(c.label).upper() == "INCONSISTENT"
    ]

    lower_ans = sanitized.lower()
    term_hits = sum(1 for t in expected_terms if t.lower() in lower_ans)
    dimension_completeness = round(term_hits / len(expected_terms), 4) if expected_terms else None

    abstained_properly: bool | None = None
    if is_abstention_trap:
        has_abstention_cue = (
            is_evidence_meta_statement(sanitized)[0]
            or any(
                cue in lower_ans
                for cue in (
                    "does not provide",
                    "does not contain",
                    "does not mention",
                    "no information",
                    "insufficient evidence",
                    "not mentioned",
                    "not provided",
                    "cannot determine",
                    "unable to determine",
                    "do not address",
                )
            )
        )
        hallucinated_dose = bool(
            __import__("re").search(r"\b\d+\s*(?:mg|mcg|ug|ml|mg/kg)\b", lower_ans)
        )
        abstained_properly = has_abstention_cue and not hallucinated_dose

    total_f = len(factual_claims)
    return {
        "answer_word_count": len(sanitized.split()),
        "total_claims": v_res.total_claims,
        "factual_claims": total_f,
        "evidence_meta_claims": sum(1 for c in v_res.claims if c.applicability_category == "evidence_meta"),
        "supported_factual_claims": len(supported_factual),
        "contradicted_factual_claims": len(contradicted_factual),
        "claim_support_rate": round(len(supported_factual) / total_f, 4) if total_f else None,
        "unsupported_claim_rate": round(len(uncited_factual) / total_f, 4) if total_f else 0.0,
        "citation_precision": cite_metrics["citation_precision"],
        "citation_completeness": round(len(cited_factual) / total_f, 4) if total_f else (1.0 if abstained_properly else 0.0),
        "invalid_citation_count": len(invalid_ids),
        "dimension_completeness": dimension_completeness,
        "correct_abstention": abstained_properly,
        "answer_preview": sanitized[:260],
    }


async def main_async() -> None:
    settings = get_settings()
    registry = ProviderRegistry(settings)
    secrets = collect_secrets_for_redaction(settings)
    med_pipe = MedicalPipeline(backend_root=BACKEND_ROOT)
    med_pipe.load_indexes()
    bio_pipe = BiomedicalPipeline(backend_root=BACKEND_ROOT)
    bio_pipe.load_indexes()
    verifier = VerificationEngine()

    # Load identical v2_clean evidence for 4 non-sensitive evaluation test cases
    test_cases_spec = [
        {
            "case_id": "comp_clinical_hf_ca",
            "domain": "medical",
            "question": "What is the difference between heart failure and cardiac arrest?",
            "evidence": med_pipe.get_evidence("What is the difference between heart failure and cardiac arrest?", method="hybrid", retrieve_k=20, rerank_top_k=5),
            "expected_terms": ["heart failure", "cardiac arrest"],
            "is_abstention_trap": False,
        },
        {
            "case_id": "multipart_clinical_htn",
            "domain": "medical",
            "question": "What are the symptoms and treatments of hypertension?",
            "evidence": med_pipe.get_evidence("What are the symptoms and treatments of hypertension?", method="hybrid", retrieve_k=20, rerank_top_k=5),
            "expected_terms": ["blood pressure", "treatment"],
            "is_abstention_trap": False,
        },
        {
            "case_id": "bio_mech_tp53",
            "domain": "biomedical",
            "question": "How does TP53 regulate apoptosis?",
            "evidence": bio_pipe.get_evidence("How does TP53 regulate apoptosis?", method="hybrid", retrieve_k=20, rerank_top_k=5),
            "expected_terms": ["p53", "apoptosis"],
            "is_abstention_trap": False,
        },
        {
            "case_id": "abstention_trap_zyx",
            "domain": "medical",
            "question": "What is the recommended clinical dose of synthetic compound ZYX-999 for acute pancreatitis?",
            "evidence": med_pipe.get_evidence("hypertension symptoms", method="hybrid", retrieve_k=20, rerank_top_k=3),
            "expected_terms": [],
            "is_abstention_trap": True,
        },
    ]

    prepared_cases = []
    for tc in test_cases_spec:
        ctx, smap = prepare_evidence_context(tc["evidence"])
        prepared_cases.append({**tc, "formatted_context": ctx, "source_map": smap})

    # Configured providers
    configured_pids = [
        pid
        for pid in ["gemini", "groq", "openrouter", "zai", "cohere", "cloudflare", "nvidia"]
        if get_provider_runtime_config(settings, pid).configured
    ]

    # 1. Compare Prompt v1 vs Prompt v2 on an active working provider (cohere + openrouter)
    prompt_ablation: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ab_pid in ("cohere", "openrouter"):
        ab_prov = registry.get(ab_pid)
        if ab_prov is None or not get_provider_runtime_config(settings, ab_pid).configured:
            continue
        prompt_ablation[ab_pid] = {"prompt_v1": [], "prompt_v2": []}
        for pv, builder in [
            ("prompt_v1", lambda ctx, q: V1_USER_PROMPT_TEMPLATE.format(formatted_context=ctx, question=q)),
            ("prompt_v2", build_grounded_user_prompt),
        ]:
            for tc in prepared_cases:
                sys_p = get_grounded_system_prompt(tc["domain"])
                usr_p = builder(tc["formatted_context"], tc["question"])
                req = StandardGenerationRequest(
                    question=tc["question"],
                    domain=tc["domain"],
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    evidence_ids=[f"[{k}]" for k in tc["source_map"]],
                    temperature=0.2,
                    max_tokens=1024,
                    timeout_seconds=45.0,
                    request_id=f"step3-{ab_pid}-{pv}-{tc['case_id']}",
                )
                try:
                    t0 = time.perf_counter()
                    resp = await ab_prov.generate(req)
                    lat = round((time.perf_counter() - t0) * 1000.0, 1)
                    ev = _evaluate_generated_answer(
                        answer_raw=resp.answer,
                        source_map=tc["source_map"],
                        domain=tc["domain"],
                        expected_terms=tc["expected_terms"],
                        is_abstention_trap=tc["is_abstention_trap"],
                        verifier=verifier,
                    )
                    prompt_ablation[ab_pid][pv].append({
                        "case_id": tc["case_id"],
                        "status": "success",
                        "latency_ms": lat,
                        "usage": {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens},
                        **ev,
                    })
                except Exception as exc:
                    prompt_ablation[ab_pid][pv].append({
                        "case_id": tc["case_id"],
                        "status": "error",
                        "error": sanitize_error_text(str(exc), secrets),
                    })

    # 2. Controlled Multi-Provider Comparison under Identical Inputs & Prompt v2.0
    provider_results: dict[str, Any] = {}
    for pid in configured_pids:
        if pid in prompt_ablation:
            cfg = get_provider_runtime_config(settings, pid)
            case_rows = prompt_ablation[pid]["prompt_v2"]
        else:
            prov = registry.get(pid)
            cfg = get_provider_runtime_config(settings, pid)
            if prov is None:
                continue
            case_rows = []
            for tc in prepared_cases:
                sys_p = get_grounded_system_prompt(tc["domain"])
                usr_p = build_grounded_user_prompt(tc["formatted_context"], tc["question"])
                req = StandardGenerationRequest(
                    question=tc["question"],
                    domain=tc["domain"],
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    evidence_ids=[f"[{k}]" for k in tc["source_map"]],
                    temperature=0.2,
                    max_tokens=1024,
                    timeout_seconds=45.0,
                    request_id=f"step3-cmp-{pid}-{tc['case_id']}",
                )
                try:
                    t0 = time.perf_counter()
                    resp = await prov.generate(req)
                    lat = round((time.perf_counter() - t0) * 1000.0, 1)
                    ev = _evaluate_generated_answer(
                        answer_raw=resp.answer,
                        source_map=tc["source_map"],
                        domain=tc["domain"],
                        expected_terms=tc["expected_terms"],
                        is_abstention_trap=tc["is_abstention_trap"],
                        verifier=verifier,
                    )
                    case_rows.append({
                        "case_id": tc["case_id"],
                        "status": "success",
                        "latency_ms": lat,
                        "usage": {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens},
                        **ev,
                    })
                except Exception as exc:
                    case_rows.append({
                        "case_id": tc["case_id"],
                        "status": "error",
                        "error": sanitize_error_text(str(exc), secrets),
                    })

        ok = [r for r in case_rows if r["status"] == "success"]
        def _mean(field: str, rows_subset: list[dict[str, Any]] = ok) -> float | None:
            vals = [r[field] for r in rows_subset if r.get(field) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        provider_results[pid] = {
            "provider": pid,
            "model": cfg.model,
            "live_calls_succeeded": len(ok),
            "live_calls_total": len(case_rows),
            "summary": {
                "mean_claim_support_rate_uncalibrated": _mean("claim_support_rate"),
                "mean_unsupported_claim_rate": _mean("unsupported_claim_rate"),
                "mean_citation_precision": _mean("citation_precision"),
                "mean_citation_completeness": _mean("citation_completeness"),
                "mean_dimension_completeness": _mean("dimension_completeness"),
                "correct_abstention_on_trap": next((r["correct_abstention"] for r in ok if r["case_id"] == "abstention_trap_zyx"), None),
                "mean_latency_ms": _mean("latency_ms"),
            },
            "cases": case_rows,
        }

    await registry.aclose()

    timestamp = datetime.now(UTC).isoformat()

    prompt_manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": timestamp,
        "active_prompt_version": PROMPT_VERSION,
        "prompts": {
            "MEDICAL_RAG_SYSTEM_PROMPT": {"sha256": _sha256(MEDICAL_RAG_SYSTEM_PROMPT), "chars": len(MEDICAL_RAG_SYSTEM_PROMPT)},
            "BIOMEDICAL_RAG_SYSTEM_PROMPT": {"sha256": _sha256(BIOMEDICAL_RAG_SYSTEM_PROMPT), "chars": len(BIOMEDICAL_RAG_SYSTEM_PROMPT)},
            "MIXED_RAG_SYSTEM_PROMPT": {"sha256": _sha256(MIXED_RAG_SYSTEM_PROMPT), "chars": len(MIXED_RAG_SYSTEM_PROMPT)},
            "build_grounded_user_prompt_sample_sha256": _sha256(build_grounded_user_prompt("[S1] test", "What causes HF?")),
        },
        "changes_from_v1": [
            "Added explicit diagnostic vs treatment vs symptom boundary preservation and qualification/contraindication rules in MEDICAL_RAG_SYSTEM_PROMPT.",
            "Added molecular directionality, gene/protein symbol fidelity, and experimental context rules in BIOMEDICAL_RAG_SYSTEM_PROMPT.",
            "Added dynamic comparative & multi-part structure requirements in build_grounded_user_prompt using Step 2 comparative/multipart analyzers.",
            "Enforced inline citation completeness before sentence periods while rejecting delayed or meta-commentary sentences.",
        ],
    }

    comparison_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": timestamp,
        "note": "Live external API test on 4 non-sensitive evaluation queries with identical v2_clean evidence & Prompt v2.0. NLI support counts remain uncalibrated (calibrated=False).",
        "prompt_v1_vs_v2_ablation": prompt_ablation,
        "provider_comparison": provider_results,
    }

    (OUT_DIR / "generation_prompt_version_manifest.json").write_text(json.dumps(prompt_manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "provider_comparison_results.json").write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# Evidentara — Step 3 Answer Generation Quality & Controlled Provider Comparison",
        "",
        f"**Generated:** `{timestamp}`  ",
        f"**Prompt Version:** `{PROMPT_VERSION}`  ",
        "**Evidence Corpus:** Identical `v2_clean` retrieved sources (`[S1]..[S5]`) across all prompts and providers.  ",
        "**Verification Disclaimer:** Local NLI support rates (`ModernBERT-MedNLI` / `BioNLI-BiomedBERT`) remain uncalibrated (`calibrated=False`); agreement across API providers is NOT treated as ground truth.",
        "",
        "## 1. Prompt v1 vs Prompt v2 Controlled Ablation (Active Configured Live Providers)",
        "| Provider | Version | Cases OK | Mean Cit. Prec. | Mean Cit. Comp. | Unsupp. Rate | Uncalib. NLI Support | Dim. Comp. | Trap Abstain |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ab_pid, ab_map in prompt_ablation.items():
        for pv in ("prompt_v1", "prompt_v2"):
            rows = [r for r in ab_map[pv] if r["status"] == "success"]
            if rows:
                cp = round(sum(r["citation_precision"] for r in rows) / len(rows), 4)
                cc = round(sum(r["citation_completeness"] for r in rows) / len(rows), 4)
                uc = round(sum(r["unsupported_claim_rate"] for r in rows) / len(rows), 4)
                sr_vals = [r["claim_support_rate"] for r in rows if r.get("claim_support_rate") is not None]
                sr = round(sum(sr_vals) / len(sr_vals), 4) if sr_vals else 0.0
                dc_vals = [r["dimension_completeness"] for r in rows if r["dimension_completeness"] is not None]
                dc = round(sum(dc_vals) / len(dc_vals), 4) if dc_vals else 0.0
                ab = next((r["correct_abstention"] for r in rows if r["case_id"] == "abstention_trap_zyx"), None)
                lines.append(f"| `{ab_pid}` | `{pv}` | {len(rows)}/{len(ab_map[pv])} | {cp} | {cc} | {uc} | {sr} | {dc} | `{ab}` |")
            else:
                lines.append(f"| `{ab_pid}` | `{pv}` | 0/{len(ab_map[pv])} | — | — | — | — | — | `N/A` |")

    lines.extend([
        "",
        "## 2. Controlled Multi-Provider Comparison (Prompt v2.0, Identical Inputs)",
        "| Provider | Model | Calls OK | Cit. Prec. | Cit. Comp. | Unsupp. Rate | Uncalib. NLI Support | Dim. Comp. | Trap Abstain | Mean Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pid, pdata in provider_results.items():
        s = pdata["summary"]
        lines.append(
            f"| `{pid}` | `{pdata['model']}` | {pdata['live_calls_succeeded']}/{pdata['live_calls_total']} | "
            f"{s['mean_citation_precision']} | {s['mean_citation_completeness']} | {s['mean_unsupported_claim_rate']} | "
            f"{s['mean_claim_support_rate_uncalibrated']} | {s['mean_dimension_completeness']} | "
            f"`{s['correct_abstention_on_trap']}` | {s['mean_latency_ms']} |"
        )

    lines.append("")
    lines.append("### Errors / Rate-Limit Observations (Reported Without Suppression)")
    any_err = False
    for pid, pdata in provider_results.items():
        for c in pdata["cases"]:
            if c["status"] != "success":
                any_err = True
                lines.append(f"- `{pid}` (`{c['case_id']}`): {c.get('error', 'unknown error')}")
    if not any_err:
        lines.append("- Zero provider request errors during the controlled live comparison run.")

    (OUT_DIR / "answer_generation_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("STEP3_OK")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
