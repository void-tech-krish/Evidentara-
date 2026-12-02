import React, { useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  ShieldAlert,
  CheckCircle2,
  CheckCircle,
  Bookmark,
  XCircle,
  AlertTriangle,
  HelpCircle,
  Layers,
  Cpu,
  Info,
} from 'lucide-react';
import { BioNLIResearchResult, ClaimItem, SourceItem } from '../../types/chat';

interface SourcePanelProps {
  domain?: string;
  sources?: SourceItem[];
  claims?: ClaimItem[];
  pipelineStatus?: string;
  answerSupportStatus?: string;
  evidenceVerified?: boolean;
  verificationStatus?: string;
  retrievalStatus?: string;
  decisionReason?: string;
  researchModels?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  unsupportedCount?: number;
  contradictedCount?: number;
  conflictingCount?: number;
}

const hasNonEmptyLogits = (rawLogits?: Record<string, number> | number[] | null): boolean => {
  if (!rawLogits) return false;
  if (Array.isArray(rawLogits)) return rawLogits.length > 0;
  return Object.keys(rawLogits).length > 0;
};

const formatRawScoreDisplay = (
  rawScore?: number | null,
  rawLogits?: Record<string, number> | number[] | null,
  status?: string
): string => {
  const normalizedStatus = status?.toLowerCase();
  if (
    normalizedStatus === 'model_unavailable' ||
    normalizedStatus === 'insufficient_input' ||
    normalizedStatus === 'not_evaluated'
  ) {
    return 'Score unavailable';
  }
  if (rawScore === undefined || rawScore === null || Number.isNaN(rawScore)) {
    return 'Score unavailable';
  }
  if (!hasNonEmptyLogits(rawLogits)) {
    return 'Score unavailable';
  }
  return rawScore.toFixed(2);
};

const formatLogits = (rawLogits?: Record<string, number> | number[] | null): string => {
  if (!hasNonEmptyLogits(rawLogits) || !rawLogits) return 'Score unavailable';
  if (Array.isArray(rawLogits)) {
    return `[${rawLogits.map((v) => v.toFixed(3)).join(', ')}]`;
  }
  return Object.entries(rawLogits)
    .map(([k, v]) => `${k}: ${v.toFixed(3)}`)
    .join(', ');
};

export const SourcePanel: React.FC<SourcePanelProps> = ({
  domain,
  sources = [],
  claims = [],
  pipelineStatus = 'rag_grounded',
  answerSupportStatus = 'grounded',
  evidenceVerified = false,
  verificationStatus = 'completed',
  retrievalStatus = 'grounded',
  decisionReason = '',
  researchModels,
  contradictedCount = 0,
}) => {
  const [isOpen, setIsOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<'claims' | 'sources'>('claims');
  const [expandedSnippets, setExpandedSnippets] = useState<Record<string, boolean>>({});

  const toggleSnippet = (idx: string | number) => {
    setExpandedSnippets((prev) => ({
      ...prev,
      [idx]: !prev[idx],
    }));
  };

  const domainColor = (domain?: string) => {
    switch (domain?.toLowerCase()) {
      case 'medical':
        return 'bg-blue-100 text-blue-800 border-blue-200';
      case 'biomedical':
        return 'bg-purple-100 text-purple-800 border-purple-200';
      default:
        return 'bg-indigo-100 text-indigo-800 border-indigo-200';
    }
  };

  const bioResearch = researchModels?.bionli_biomedbert;
  const hasUncalibratedClaims = claims.some(
    (c) => c.calibrated !== true || c.calibration_status === 'not_calibrated'
  );
  const hasUncalibratedBioNLI =
    Boolean(bioResearch?.enabled && !bioResearch?.calibrated) ||
    claims.some(
      (c) =>
        (c.native_task === 'binary_mechanistic_consistency' || Boolean(c.research_models?.bionli_biomedbert)) &&
        !c.calibrated
    );

  // Never show green Verified badge when claims/models remain uncalibrated or response is ungrounded/partial
  const isUngroundedOrPartial =
    pipelineStatus === 'ungrounded_fallback' ||
    pipelineStatus === 'rag_partially_grounded' ||
    answerSupportStatus === 'not_supported_by_retrieved_evidence' ||
    answerSupportStatus === 'partially_grounded';
  const effectiveVerified =
    Boolean(evidenceVerified) && !hasUncalibratedClaims && !hasUncalibratedBioNLI && !isUngroundedOrPartial;
  const allClaimsSupportedUncalibrated =
    claims.length > 0 &&
    !effectiveVerified &&
    !isUngroundedOrPartial &&
    claims.every(
      (c) =>
        c.status?.toLowerCase() === 'supported' ||
        c.label?.toUpperCase() === 'CONSISTENT'
    );
  const evaluationCompleteUnverified =
    claims.length > 0 &&
    !effectiveVerified &&
    !allClaimsSupportedUncalibrated &&
    verificationStatus === 'completed';

  const normalizedDomain = (
    domain ||
    claims.find((c) => c.domain)?.domain ||
    sources.find((s) => s.domain)?.domain ||
    'medical'
  ).toLowerCase();
  const hasMedicalScope =
    normalizedDomain === 'medical' ||
    normalizedDomain === 'mixed' ||
    claims.some((c) => c.domain?.toLowerCase() === 'medical');
  const hasBiomedicalScope =
    normalizedDomain === 'biomedical' ||
    normalizedDomain === 'mixed' ||
    claims.some((c) => c.domain?.toLowerCase() === 'biomedical');

  const isEvidenceMetaClaim = (claim: ClaimItem): boolean =>
    claim.applicability_category === 'evidence_meta' ||
    claim.applicability_status === 'evidence_meta';

  const clinicalClaims = claims.filter((c) => !isEvidenceMetaClaim(c));
  const evidenceMetaClaims = claims.filter(isEvidenceMetaClaim);

  const medicalClaims = clinicalClaims.filter(
    (c) => !c.domain || c.domain.toLowerCase() === 'medical'
  );
  const evaluatedMedicalClaims = medicalClaims.filter(
    (c) => c.model_name && !c.model_name.startsWith('N/A')
  );
  const showMedicalCard = hasMedicalScope && claims.length > 0;
  const showBioCard = hasBiomedicalScope && Boolean(bioResearch);

  // Build normalized set of source IDs actually bound to atomic claims (excluding invalid tags)
  const boundCitationIds = new Set<string>();
  claims.forEach((claim) => {
    const invalidSet = new Set(
      (claim.invalid_source_ids || []).map((id) => id.replace(/[\[\]]/g, '').trim())
    );
    (claim.source_ids || []).forEach((sid) => {
      const normalized = sid.replace(/[\[\]]/g, '').trim();
      if (normalized && !invalidSet.has(normalized)) {
        boundCitationIds.add(normalized);
      }
    });
  });

  const isBioNLIClaim = (claim: ClaimItem): boolean =>
    claim.native_task === 'binary_mechanistic_consistency' ||
    Boolean(claim.research_models?.bionli_biomedbert) ||
    claim.label === 'CONSISTENT' ||
    claim.label === 'INCONSISTENT';

  const claimStatusBadge = (claim: ClaimItem) => {
    if (claim.status?.toLowerCase() === 'model_unavailable') {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-100 text-rose-800 border border-rose-300">
          <XCircle className="w-3 h-3 text-rose-600" />
          MODEL UNAVAILABLE
        </span>
      );
    }

    if (isEvidenceMetaClaim(claim)) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-slate-100 text-slate-700 border border-slate-300">
          <Info className="w-3 h-3 text-slate-600" />
          EVIDENCE COVERAGE
        </span>
      );
    }

    if (isBioNLIClaim(claim)) {
      const upperLabel = String(claim.label || '').toUpperCase();
      if (upperLabel === 'CONSISTENT') {
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-purple-100 text-purple-900 border border-purple-300">
            <Cpu className="w-3 h-3 text-purple-700" />
            BIO NLI CONSISTENT
          </span>
        );
      }
      if (upperLabel === 'INCONSISTENT') {
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-100 text-amber-900 border border-amber-300">
            <AlertTriangle className="w-3 h-3 text-amber-700" />
            BIO NLI INCONSISTENT
          </span>
        );
      }
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-slate-100 text-slate-700 border border-slate-300">
          <HelpCircle className="w-3 h-3 text-slate-500" />
          NOT EVALUATED
        </span>
      );
    }

    switch (claim.status?.toLowerCase()) {
      case 'supported':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-100 text-emerald-800 border border-emerald-300">
            <CheckCircle className="w-3 h-3 text-emerald-600" />
            SUPPORTED
          </span>
        );
      case 'contradicted':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-100 text-rose-800 border border-rose-300">
            <XCircle className="w-3 h-3 text-rose-600" />
            CONTRADICTED
          </span>
        );
      case 'conflicting_evidence':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-orange-100 text-orange-800 border border-orange-300">
            <AlertTriangle className="w-3 h-3 text-orange-600" />
            CONFLICTING EVIDENCE
          </span>
        );
      case 'insufficient_evidence':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-100 text-amber-800 border border-amber-300">
            <AlertTriangle className="w-3 h-3 text-amber-600" />
            INSUFFICIENT EVIDENCE
          </span>
        );
      case 'low_confidence':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-yellow-100 text-yellow-800 border border-yellow-300">
            <AlertTriangle className="w-3 h-3 text-yellow-600" />
            LOW CONFIDENCE
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-slate-100 text-slate-700 border border-slate-300">
            <HelpCircle className="w-3 h-3 text-slate-500" />
            NOT EVALUATED
          </span>
        );
    }
  };

  const formatSourceBadgeLabel = (label: string, status?: string, nativeTask?: string | null) => {
    if (status === 'model_unavailable' || label === 'model_unavailable') {
      return 'MODEL UNAVAILABLE';
    }
    if (label === 'not_evaluated' || label === 'NOT_EVALUATED') {
      return 'NOT EVALUATED';
    }
    if (nativeTask === 'binary_mechanistic_consistency' || label === 'CONSISTENT' || label === 'INCONSISTENT') {
      return label === 'CONSISTENT' ? 'BIO NLI CONSISTENT' : 'BIO NLI INCONSISTENT';
    }
    return label;
  };

  const hasClaims = claims && claims.length > 0;

  const renderClaimCard = (claim: ClaimItem) => {
    const claimBio = claim.research_models?.bionli_biomedbert;
    const claimIsBio = isBioNLIClaim(claim);
    const isMeta = isEvidenceMetaClaim(claim);
    return (
      <div
        key={claim.claim_id}
        className="p-3 bg-white rounded-lg border border-slate-200 shadow-[0_1px_2px_rgba(0,0,0,0.03)] space-y-2"
      >
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-mono font-bold px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 text-[11px]">
              {claim.claim_id}
            </span>
            {claimStatusBadge(claim)}
            {claim.domain && (
              <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${domainColor(claim.domain)}`}>
                {claim.domain}
              </span>
            )}
            {claim.applicability_category && (
              <span
                className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                  claim.applicability_status === 'out_of_scope' || claim.applicability_status === 'evidence_meta'
                    ? 'bg-slate-100 text-slate-700 border-slate-300'
                    : claim.applicability_status === 'insufficient_context'
                      ? 'bg-amber-50 text-amber-800 border-amber-300'
                      : 'bg-purple-50 text-purple-800 border-purple-200'
                }`}
              >
                {claim.applicability_category}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 text-[10px] text-slate-500 flex-wrap">
            {claim.model_name && (
              <span className="font-mono bg-slate-50 px-1.5 py-0.5 rounded border border-slate-200 text-slate-700">
                {claim.model_name.includes('modernbert')
                  ? claim.status === 'model_unavailable'
                    ? 'ModernBERT-MedNLI (Model Unavailable)'
                    : 'ModernBERT-MedNLI'
                  : claim.model_name}
              </span>
            )}
            {claim.latency_ms !== undefined && claim.latency_ms !== null && (
              <span className="font-mono text-[9px] text-slate-500">
                {claim.latency_ms}ms
              </span>
            )}
            <span className="font-mono bg-slate-50 px-1.5 py-0.5 rounded border border-slate-200 text-slate-600 text-[9px]">
              Raw Logit: {formatRawScoreDisplay(claim.raw_score, claim.raw_logits, claim.status)}
            </span>
            <span className="px-1.5 py-0.5 rounded border border-amber-200 bg-amber-50 text-amber-700 text-[9px] font-medium">
              {claim.calibration_status || 'not_calibrated'} (Uncalibrated)
            </span>
          </div>
        </div>

        {/* Claim Text */}
        <div className="text-xs font-medium text-slate-800 bg-slate-50 p-2 rounded border border-slate-100">
          "{claim.claim_text}"
        </div>

        {/* Native BioNLI Binary Summary */}
        {claimIsBio && claimBio && (
          <div className="text-[10px] bg-purple-50/50 border border-purple-200/80 rounded p-2 space-y-1 font-mono text-purple-950">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span>Native Task: {claimBio.native_task} (0=INCONSISTENT, 1=CONSISTENT)</span>
              <span>Raw Logits: {formatLogits(claimBio.raw_logits)}</span>
            </div>
            {claimBio.uncalibrated_probabilities &&
              claimBio.uncalibrated_probabilities.consistent !== undefined && (
                <div className="flex items-center gap-3 text-[10px]">
                  <span>
                    CONSISTENT: {(claimBio.uncalibrated_probabilities.consistent * 100).toFixed(1)}%
                  </span>
                  <span>
                    INCONSISTENT: {(claimBio.uncalibrated_probabilities.inconsistent * 100).toFixed(1)}%
                  </span>
                  <span className="text-amber-700 font-sans ml-auto">
                    Uncalibrated ({claimBio.calibration_status})
                  </span>
                </div>
              )}
          </div>
        )}

        {/* Bound Citations and Sources */}
        <div className="flex flex-col gap-1.5 text-[11px] text-slate-500 pt-1 border-t border-slate-100">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="font-semibold text-slate-600">Bound Citations:</span>
              {claim.source_ids.length > 0 ? (
                claim.source_ids.map((sid) => {
                  const markedInvalid = claim.invalid_source_ids?.includes(sid) ?? false;
                  const isValid =
                    !markedInvalid &&
                    sources.some(
                      (s) =>
                        s.source_id === sid ||
                        `[${s.source_id}]` === sid ||
                        s.source_id === sid.replace(/[\[\]]/g, '')
                    );
                  return isValid ? (
                    <span
                      key={sid}
                      className="font-mono font-bold px-1.5 py-0.2 rounded bg-indigo-50 border border-indigo-200 text-indigo-700 text-[10px]"
                    >
                      {sid}
                    </span>
                  ) : (
                    <span
                      key={sid}
                      className="font-mono font-bold px-1.5 py-0.2 rounded bg-rose-50 border border-rose-300 text-rose-700 text-[10px]"
                      title="Citation tag does not exist in retrieved evidence pool"
                    >
                      {sid} (Invalid Citation)
                    </span>
                  );
                })
              ) : isMeta ? (
                <span className="text-slate-600 font-medium text-[10px]">Coverage commentary</span>
              ) : (
                <span className="text-rose-600 font-semibold text-[10px]">Uncited claim</span>
              )}
            </div>

            {!isMeta && claim.contradicting_sources && claim.contradicting_sources.length > 0 && (
              <span className="text-rose-700 font-bold text-[10px] bg-rose-50 px-1.5 py-0.5 rounded border border-rose-200">
                Contradicted by: {claim.contradicting_sources.join(', ')}
              </span>
            )}
          </div>

          {/* Status Rationales */}
          {claim.status === 'model_unavailable' && (
            <div className="text-[10px] text-rose-800 bg-rose-50 p-2 rounded border border-rose-200">
              <span className="font-semibold block mb-0.5 flex items-center gap-1">
                <XCircle className="w-3 h-3 text-rose-600" />
                Pretrained Model Unavailable
              </span>
              <span>
                {claim.domain === 'biomedical'
                  ? 'Trained BioNLI-BiomedBERT model is unavailable or failed checkpoint verification.'
                  : 'Pretrained ModernBERT MedNLI model is unavailable or failed to load.'}{' '}
                Silent fallback to heuristic verification is strictly disabled to prevent false confidence.
                Evaluation halted (Status: MODEL_UNAVAILABLE).
              </span>
            </div>
          )}
          {claim.status === 'not_evaluated' && (
            <div className="text-[10px] text-slate-700 bg-slate-50 px-2 py-1 rounded border border-slate-200">
              {isMeta
                ? `Evidence coverage limitation: ${claim.applicability_reason || 'Retrieved passages do not provide sufficient information to evaluate or compare.'}`
                : claim.applicability_category === 'ungrounded_fallback'
                  ? 'Ungrounded AI Fallback (no_relevant_evidence): No relevant retrieved passages were available; local NLI was not run against unrelated sources.'
                  : claim.applicability_status === 'out_of_scope' && claim.applicability_reason
                    ? `Out-of-Scope (${claim.applicability_category}): ${claim.applicability_reason}`
                    : 'Status: NOT EVALUATED. Claim lacked valid cited evidence passages, or required model was unavailable.'}
            </div>
          )}
          {claim.status === 'insufficient_evidence' && (
            <div className="text-[10px] text-amber-800 bg-amber-50 px-2 py-1 rounded border border-amber-200">
              {claim.applicability_category === 'ungrounded_supplement'
                ? 'AI General-Knowledge Supplement: No retrieved evidence covered this sub-topic; not supported by retrieved sources.'
                : claim.label === 'INCONSISTENT'
                  ? 'BioNLI-BiomedBERT predicted INCONSISTENT (model-predicted mechanistic inconsistency; uncalibrated score, not automatically equated to clinical contradiction).'
                  : claim.applicability_status === 'insufficient_context' && claim.applicability_reason
                    ? `Context Adequacy Check: ${claim.applicability_reason}`
                    : 'Status: Insufficient Evidence. Retrieved passages do not contain adequate support for this factual claim.'}
            </div>
          )}
          {claim.evidence_provenance?.some((p) => p.aggregation_applied) && (
            <div className="text-[9px] font-mono text-indigo-800 bg-indigo-50/70 px-2 py-1 rounded border border-indigo-200">
              Parent-Doc Context Aggregated:{' '}
              {claim.evidence_provenance
                .filter((p) => p.aggregation_applied)
                .map((p) => `${p.parent_doc_id} [${(p.aggregated_chunk_ids || []).join(', ')}]`)
                .join('; ')}
            </div>
          )}
          {claim.status === 'conflicting_evidence' && (
            <div className="text-[10px] text-orange-800 bg-orange-50 px-2 py-1 rounded border border-orange-200">
              Status: Conflicting Evidence. Multiple cited sources present incompatible or conflicting findings for this assertion.
            </div>
          )}

          {/* Source Evaluations Breakdown */}
          {claim.evidence_sources && claim.evidence_sources.length > 0 && (
            <div className="mt-1 space-y-1">
              <span className="text-[10px] font-semibold text-slate-600">Source Evaluations:</span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                {claim.evidence_sources.map((se, seIdx) => {
                  const seIsBio =
                    se.native_task === 'binary_mechanistic_consistency' ||
                    se.label === 'CONSISTENT' ||
                    se.label === 'INCONSISTENT' ||
                    (se.probabilities && se.probabilities.consistent !== undefined);
                  const badgeLabel = formatSourceBadgeLabel(se.label, se.status, se.native_task);

                  return (
                    <div
                      key={seIdx}
                      className="text-[10px] p-2 rounded bg-slate-50 border border-slate-200 flex flex-col gap-1"
                    >
                      <div className="flex items-center justify-between gap-1 flex-wrap">
                        <div className="flex items-center gap-1 font-mono">
                          <span className="font-bold text-slate-700">{se.source_id}</span>
                          <span
                            className={`px-1.5 py-0.2 rounded text-[9px] font-bold ${se.status === 'model_unavailable' || se.label === 'model_unavailable'
                              ? 'text-rose-700 bg-rose-50 border border-rose-300'
                              : se.label === 'CONSISTENT'
                                ? 'text-purple-800 bg-purple-100 border border-purple-300'
                                : se.label === 'INCONSISTENT'
                                  ? 'text-amber-800 bg-amber-100 border border-amber-300'
                                  : se.label === 'entailment'
                                    ? 'text-emerald-700 bg-emerald-50 border border-emerald-200'
                                    : se.label === 'contradiction'
                                      ? 'text-rose-700 bg-rose-50 border border-rose-200'
                                      : 'text-slate-600 bg-slate-100 border border-slate-200'
                              }`}
                          >
                            {badgeLabel}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 text-slate-500 font-mono text-[9px]">
                          {se.pmid && <span>PMID:{se.pmid}</span>}
                          {se.latency_ms !== undefined && se.latency_ms !== null && (
                            <span>{se.latency_ms}ms</span>
                          )}
                          <span>
                            Raw Logit: {formatRawScoreDisplay(se.raw_score, se.raw_logits, se.status)}
                          </span>
                        </div>
                      </div>

                      {se.snippet && (
                        <div className="text-[9px] text-slate-600 line-clamp-2 italic">
                          "{se.snippet}"
                        </div>
                      )}

                      {hasNonEmptyLogits(se.raw_logits) && (
                        <div className="text-[9px] text-slate-500 font-mono">
                          Logits: {formatLogits(se.raw_logits)}
                        </div>
                      )}

                      {se.probabilities && (
                        <div className="flex items-center gap-2 text-[9px] text-slate-500 pt-0.5 border-t border-slate-100 font-mono">
                          {seIsBio ? (
                            <>
                              <span>
                                CONSISTENT: {((se.probabilities.consistent ?? 0) * 100).toFixed(1)}%
                              </span>
                              <span>
                                INCONSISTENT: {((se.probabilities.inconsistent ?? 0) * 100).toFixed(1)}%
                              </span>
                            </>
                          ) : (
                            <>
                              <span>E: {((se.probabilities.entailment ?? 0) * 100).toFixed(0)}%</span>
                              <span>N: {((se.probabilities.neutral ?? 0) * 100).toFixed(0)}%</span>
                              <span>C: {((se.probabilities.contradiction ?? 0) * 100).toFixed(0)}%</span>
                            </>
                          )}
                          <span className="text-amber-600 ml-auto font-sans text-[8px]">(Uncalibrated)</span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="mt-3 pt-2 border-t border-slate-200/80 text-xs">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center justify-between w-full text-slate-600 hover:text-slate-900 font-medium py-1 focus:outline-none transition-colors"
      >
        <span className="flex items-center gap-2">
          <BookOpen className="w-3.5 h-3.5 text-indigo-600" />
          <span className="font-semibold text-slate-800">
            {hasClaims
              ? `Evidence Verification (${claims.length} Claims • ${
                  effectiveVerified
                    ? 'Verified'
                    : allClaimsSupportedUncalibrated
                      ? 'CLAIM EVALUATION COMPLETE — UNCALIBRATED'
                      : evaluationCompleteUnverified
                        ? 'EVALUATION COMPLETE — UNVERIFIED'
                        : 'Pending Evaluation'
                })`
              : sources.length > 0
                ? `${sources.length} Grounded Evidence Source${sources.length > 1 ? 's' : ''}`
                : 'Evidence Sources & Claim Verification'}
          </span>

          {hasClaims && (
            <span
              className={`text-[9px] font-bold uppercase tracking-wider px-1.5 py-0.2 rounded border ${effectiveVerified
                ? 'bg-emerald-50 text-emerald-700 border-emerald-300'
                : 'bg-amber-50 text-amber-800 border-amber-300'
                }`}
            >
              {effectiveVerified
                ? 'Verified'
                : allClaimsSupportedUncalibrated
                  ? 'CLAIM EVALUATION COMPLETE — UNCALIBRATED'
                  : evaluationCompleteUnverified
                    ? 'EVALUATION COMPLETE — UNVERIFIED'
                    : 'Not Evaluated'}
            </span>
          )}
          {contradictedCount > 0 && (
            <span className="text-[9px] font-bold px-1.5 py-0.2 rounded bg-rose-100 text-rose-800 border border-rose-200">
              {contradictedCount} Contradicted
            </span>
          )}
        </span>
        {isOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
      </button>

      {isOpen && (
        <div className="mt-2 p-3 bg-slate-50/80 rounded-xl border border-slate-200 space-y-3">
          {/* Tabs: Claims vs Sources */}
          {hasClaims && (
            <div className="flex border-b border-slate-200 text-xs gap-4 mb-2">
              <button
                onClick={() => setActiveTab('claims')}
                className={`pb-1.5 font-semibold transition-colors flex items-center gap-1.5 ${activeTab === 'claims'
                  ? 'border-b-2 border-indigo-600 text-indigo-700'
                  : 'text-slate-500 hover:text-slate-800'
                  }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Claim Verification ({claims.length})</span>
              </button>
              <button
                onClick={() => setActiveTab('sources')}
                className={`pb-1.5 font-semibold transition-colors flex items-center gap-1.5 ${activeTab === 'sources'
                  ? 'border-b-2 border-indigo-600 text-indigo-700'
                  : 'text-slate-500 hover:text-slate-800'
                  }`}
              >
                <BookOpen className="w-3.5 h-3.5" />
                <span>Retrieved Evidence ({sources.length})</span>
              </button>
            </div>
          )}

          {/* Metadata Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] pb-2 border-b border-slate-200/70">
            <div className="flex items-center justify-between bg-white px-2.5 py-1.5 rounded-lg border border-slate-100">
              <span className="text-slate-500">Pipeline Stage:</span>
              <span className="font-mono font-medium text-slate-800">{pipelineStatus}</span>
            </div>
            <div className="flex items-center justify-between bg-white px-2.5 py-1.5 rounded-lg border border-slate-100">
              <span className="text-slate-500">Retrieval Status:</span>
              <span
                className={`font-mono font-semibold ${
                  retrievalStatus === 'grounded' || retrievalStatus === 'success'
                    ? 'text-emerald-700'
                    : 'text-amber-700'
                }`}
              >
                {retrievalStatus}
              </span>
            </div>
          </div>

          {/* Domain-Specific Verifier Status Cards */}
          {showMedicalCard && (
            <div className="p-2.5 rounded-lg bg-blue-50/70 border border-blue-200 text-[11px] space-y-1">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-blue-950">
                  <Cpu className="w-3.5 h-3.5 text-blue-700" />
                  <span>
                    {evaluatedMedicalClaims.some((c) => c.model_name?.includes('modernbert'))
                      ? 'ModernBERT-MedNLI'
                      : evaluatedMedicalClaims[0]?.model_name || 'ModernBERT-MedNLI'}
                  </span>
                  <span
                    className={`px-1.5 py-0.2 rounded text-[9px] font-bold border ${
                      medicalClaims.some((c) => c.status === 'model_unavailable')
                        ? 'bg-rose-100 text-rose-800 border-rose-300'
                        : evaluatedMedicalClaims.length > 0
                          ? 'bg-blue-100 text-blue-800 border-blue-300'
                          : 'bg-slate-100 text-slate-600 border-slate-300'
                    }`}
                  >
                    {medicalClaims.some((c) => c.status === 'model_unavailable')
                      ? 'UNAVAILABLE'
                      : evaluatedMedicalClaims.length > 0
                        ? 'ACTIVE'
                        : 'STANDBY (NO CITED CLAIMS)'}
                  </span>
                </div>
                <span className="px-1.5 py-0.2 rounded border border-amber-200 bg-amber-50 text-amber-800 text-[9px] font-semibold">
                  calibration_status: {evaluatedMedicalClaims[0]?.calibration_status || 'not_calibrated'}
                </span>
              </div>
              <div className="text-[10px] text-blue-900 flex flex-wrap gap-x-3 gap-y-0.5">
                <span>
                  Domain Verifier: <code className="font-mono">medical_nli</code> (3-Way Clinical Entailment)
                </span>
                <span>
                  Evaluated Claims: {evaluatedMedicalClaims.length} / {medicalClaims.length}
                </span>
              </div>
            </div>
          )}

          {showBioCard && bioResearch && (
            <div className="p-2.5 rounded-lg bg-purple-50/70 border border-purple-200 text-[11px] space-y-1">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-purple-950">
                  <Cpu className="w-3.5 h-3.5 text-purple-700" />
                  <span>{bioResearch.model_name || 'BioNLI-BiomedBERT'}</span>
                  <span
                    className={`px-1.5 py-0.2 rounded text-[9px] font-bold border ${bioResearch.enabled
                      ? 'bg-purple-100 text-purple-800 border-purple-300'
                      : 'bg-slate-100 text-slate-600 border-slate-300'
                      }`}
                  >
                    {bioResearch.enabled ? 'ACTIVE' : 'INACTIVE'}
                  </span>
                </div>
                <span className="px-1.5 py-0.2 rounded border border-amber-200 bg-amber-50 text-amber-800 text-[9px] font-semibold">
                  calibration_status: {bioResearch.calibration_status || 'not_calibrated'}
                </span>
              </div>
              <div className="text-[10px] text-purple-900 flex flex-wrap gap-x-3 gap-y-0.5">
                <span>
                  Native Task: <code className="font-mono">{bioResearch.native_task}</code> (Binary Mechanistic Consistency)
                </span>
                {bioResearch.latency_ms !== undefined && bioResearch.latency_ms !== null && (
                  <span className="font-mono">Latency: {bioResearch.latency_ms}ms</span>
                )}
              </div>
            </div>
          )}

          {/* Verification Status Banner */}
          <div
            className={`p-2.5 rounded-lg border text-[11px] flex items-start gap-2 ${effectiveVerified
              ? 'bg-emerald-50/90 border-emerald-200/80 text-emerald-950'
              : 'bg-amber-50/90 border-amber-200/80 text-amber-950'
              }`}
          >
            {effectiveVerified ? (
              <CheckCircle className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
            ) : (
              <ShieldAlert className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            )}
            <div>
              <div className="font-semibold flex items-center gap-1.5 mb-0.5 flex-wrap">
                <span>
                  {effectiveVerified
                    ? 'All Claims Entailed by Cited Evidence'
                    : allClaimsSupportedUncalibrated
                      ? 'CLAIM EVALUATION COMPLETE — UNCALIBRATED'
                      : evaluationCompleteUnverified
                        ? 'EVALUATION COMPLETE — UNVERIFIED'
                        : 'Evidence Verification: Not Evaluated'}
                </span>
              </div>
              <p className="leading-relaxed opacity-90">
                {decisionReason ||
                  (effectiveVerified
                    ? 'Every extracted factual proposition is strictly entailed by cited literature under domain NLI models.'
                    : allClaimsSupportedUncalibrated
                      ? 'Active domain NLI models evaluated all cited claims without contradiction, but overall evidence_verified remains false because calibrated=false (calibration_status=not_calibrated, confidence=null).'
                      : 'Evidence verified is false. NLI classification assesses evidence support; this research prototype is not calibrated or clinically validated.')}
              </p>
            </div>
          </div>

          {/* TAB 1: CLAIMS VIEW */}
          {(!hasClaims || activeTab === 'claims') && hasClaims && (
            <div className="space-y-3 pt-1">
              {clinicalClaims.length > 0 && (
                <div className="space-y-2">
                  <span className="font-semibold text-slate-700 block text-xs">
                    Atomic Claim Evaluations ({clinicalClaims.length}):
                  </span>
                  {clinicalClaims.map((claim) => renderClaimCard(claim))}
                </div>
              )}

              {evidenceMetaClaims.length > 0 && (
                <div className="space-y-2 pt-2 border-t border-slate-200/80">
                  <span className="font-semibold text-slate-700 block text-xs">
                    Evidence Coverage Notices ({evidenceMetaClaims.length}):
                  </span>
                  <div className="text-[11px] text-slate-600 bg-slate-100/80 px-2.5 py-1.5 rounded-lg border border-slate-200">
                    Evidence coverage limitation: Retrieved passages did not fully cover one or more parts of the query; these statements are recorded separately without clinical NLI contradiction scoring.
                  </div>
                  {evidenceMetaClaims.map((claim) => renderClaimCard(claim))}
                </div>
              )}
            </div>
          )}

          {/* TAB 2: SOURCES VIEW */}
          {(!hasClaims || activeTab === 'sources') && sources.length > 0 && (
            <div className="space-y-2 pt-1">
              <span className="font-semibold text-slate-700 block text-xs">
                Reranked Evidence Passages:
              </span>
              {sources.map((src, idx) => {
                const isExpanded = !!expandedSnippets[idx];
                const snippetText = src.snippet || '';
                const shortSnippet =
                  snippetText.length > 180 && !isExpanded ? `${snippetText.substring(0, 180)}...` : snippetText;
                const normalizedSrcId = (src.source_id || `S${idx + 1}`).replace(/[\[\]]/g, '').trim();
                const isBoundToClaim = hasClaims
                  ? Boolean(src.cited) && boundCitationIds.has(normalizedSrcId)
                  : Boolean(src.cited);

                return (
                  <div
                    key={src.chunk_id || idx}
                    className="p-2.5 bg-white rounded-lg border border-slate-200 shadow-[0_1px_2px_rgba(0,0,0,0.03)] space-y-1.5"
                  >
                    <div className="flex items-center justify-between flex-wrap gap-1.5">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-bold px-1.5 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-indigo-700 text-[10px]">
                          {src.source_id || `[S${idx + 1}]`}
                        </span>
                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${domainColor(src.domain)}`}>
                          {src.domain}
                        </span>
                        {src.retrieved_not_used ? (
                          <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-300 text-[10px] font-medium">
                            Retrieved — Not Used (Irrelevant / Excluded)
                          </span>
                        ) : isBoundToClaim ? (
                          <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 text-[10px] font-medium">
                            <CheckCircle2 className="w-2.5 h-2.5" /> Cited
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200 text-[10px] font-medium">
                            Retrieved — Not Cited
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        {src.reranker_score !== undefined && src.reranker_score !== null && (
                          <span className="font-mono text-[10px] text-slate-500 bg-slate-100 px-1.5 py-0.5 rounded">
                            Reranker: {src.reranker_score.toFixed(3)}
                          </span>
                        )}
                        {src.pmid && (
                          <a
                            href={`https://pubmed.ncbi.nlm.nih.gov/${src.pmid}/`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-0.5 text-blue-600 hover:text-blue-800 text-[10px] font-medium underline"
                          >
                            PMID:{src.pmid}
                            <ExternalLink className="w-2.5 h-2.5" />
                          </a>
                        )}
                        {src.source_url && !src.pmid && (
                          <a
                            href={src.source_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-0.5 text-blue-600 hover:text-blue-800 text-[10px] font-medium underline"
                          >
                            Source Link
                            <ExternalLink className="w-2.5 h-2.5" />
                          </a>
                        )}
                      </div>
                    </div>

                    {src.title && (
                      <div className="text-[11px] font-semibold text-slate-800 flex items-center gap-1">
                        <Bookmark className="w-3 h-3 text-slate-400 shrink-0" />
                        <span className="truncate">{src.title}</span>
                      </div>
                    )}

                    <div className="text-[11px] text-slate-600 leading-relaxed bg-slate-50 p-2 rounded border border-slate-100">
                      <span>{shortSnippet}</span>
                      {snippetText.length > 180 && (
                        <button
                          onClick={() => toggleSnippet(idx)}
                          className="ml-1.5 text-indigo-600 hover:text-indigo-800 font-medium underline focus:outline-none"
                        >
                          {isExpanded ? 'Show less' : 'Read more'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {!hasClaims && sources.length === 0 && (
            <div className="text-[11px] text-slate-500 italic py-1">
              No evidence sources or claims attached to this generation.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
