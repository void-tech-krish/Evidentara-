import React, { useState } from 'react';
import { ChatMessage } from '../../types/chat';
import { SourcePanel } from './SourcePanel';
import { Copy, Check, Clock, Bot, User, ShieldAlert, AlertTriangle, Info } from 'lucide-react';

interface MessageBubbleProps {
  message: ChatMessage;
}

export const MessageBubble: React.FC<MessageBubbleProps> = ({ message }) => {
  const isUser = message.role === 'user';
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const domainBadgeClasses: Record<string, string> = {
    medical: 'bg-blue-100 text-blue-800 border-blue-200',
    biomedical: 'bg-purple-100 text-purple-800 border-purple-200',
    mixed: 'bg-indigo-100 text-indigo-800 border-indigo-200',
  };

  const isEvidenceMetaClaim = (c: { applicability_category?: string | null; applicability_status?: string | null }) =>
    c.applicability_category === 'evidence_meta' || c.applicability_status === 'evidence_meta';
  const evidenceMetaClaims = (message.claims || []).filter(isEvidenceMetaClaim);

  const formatProviderLabel = (provider?: string): string => {
    switch ((provider || '').toLowerCase()) {
      case 'gemini':
        return 'Google Gemini';
      case 'groq':
        return 'GroqCloud';
      case 'openrouter':
        return 'OpenRouter';
      case 'zai':
        return 'Z.ai GLM';
      case 'cohere':
        return 'Cohere';
      case 'cloudflare':
        return 'Cloudflare Workers AI';
      case 'nvidia':
        return 'NVIDIA NIM';
      default:
        return provider || 'LLM Provider';
    }
  };

  const localVerifierLabel =
    message.domain === 'biomedical'
      ? 'Local Biomedical NLI (BioNLI-BiomedBERT)'
      : message.domain === 'mixed'
        ? 'Local Dual-Domain NLI (MedNLI + BioNLI)'
        : 'Local Medical NLI (ModernBERT-MedNLI)';

  const isAbstention =
    message.retrieval_status === 'insufficient_evidence' ||
    message.content.includes('Insufficient evidence was found in the current Evidentara knowledge base');

  const isUngroundedFallback =
    message.pipeline_status === 'ungrounded_fallback' ||
    message.answer_support_status === 'not_supported_by_retrieved_evidence';

  const isPartiallyGrounded =
    message.pipeline_status === 'rag_partially_grounded' ||
    message.answer_support_status === 'partially_grounded';

  // Format content with highlighted citation pills e.g. [S1], [S1, S2], [S1, S2, S3]
  const renderFormattedContent = (text: string) => {
    if (isUser) {
      return text;
    }

    const parts = text.split(/(\[\s*S\d+\s*(?:,\s*S\d+\s*)*\])/g);
    return parts.map((part, index) => {
      if (/^\[\s*S\d+\s*(?:,\s*S\d+\s*)*\]$/.test(part)) {
        return (
          <span
            key={index}
            className="inline-flex items-center px-1.5 py-0.2 mx-0.5 rounded text-[11px] font-mono font-semibold bg-indigo-100 text-indigo-700 border border-indigo-200 cursor-default select-none shadow-xs"
            title={`Citation ${part}`}
          >
            {part}
          </span>
        );
      }
      return part;
    });
  };

  return (
    <div className={`flex gap-3 my-4 ${isUser ? 'justify-end' : 'justify-start'}`}>
      {!isUser && (
        <div className="w-8 h-8 rounded-full bg-slate-900 text-white flex items-center justify-center shrink-0 shadow-sm mt-1">
          <Bot className="w-4 h-4" />
        </div>
      )}

      <div
        className={`max-w-[85%] sm:max-w-[75%] rounded-2xl px-4 py-3 shadow-sm ${isUser
          ? 'bg-indigo-600 text-white rounded-br-none'
          : message.isError
            ? 'bg-rose-50 text-rose-900 border border-rose-200 rounded-bl-none'
            : 'bg-white text-slate-800 border border-slate-200/90 rounded-bl-none'
          }`}
      >
        {/* Header Metadata */}
        <div className="flex items-center justify-between gap-3 mb-1.5 text-[11px] opacity-80">
          <div className="flex items-center gap-1.5">
            {isUser ? (
              <span className="font-semibold">You</span>
            ) : (
              <span className="font-semibold">{message.model || 'Evidentara LLM'}</span>
            )}

            {message.domain && (
              <span
                className={`px-1.5 py-0.2 rounded uppercase text-[9px] font-bold border ${isUser
                  ? 'bg-indigo-700 text-indigo-100 border-indigo-500'
                  : domainBadgeClasses[message.domain] || 'bg-slate-100 text-slate-700 border-slate-200'
                  }`}
              >
                {message.domain}
              </span>
            )}

            {!isUser && message.claims && message.claims.length > 0 && (() => {
              const hasUncalibratedClaims = message.claims.some(
                (c) => c.calibrated !== true || c.calibration_status === 'not_calibrated'
              );
              const hasUncalibratedBioNLI = Boolean(
                message.research_models?.bionli_biomedbert?.enabled &&
                !message.research_models?.bionli_biomedbert?.calibrated
              ) || message.claims.some(
                (c) => (c.native_task === 'binary_mechanistic_consistency' || Boolean(c.research_models?.bionli_biomedbert)) && !c.calibrated
              );
              const canShowGreenVerified =
                Boolean(message.evidence_verified) && !hasUncalibratedClaims && !hasUncalibratedBioNLI &&
                !isUngroundedFallback &&
                !isPartiallyGrounded;
              const bioInconsistentCount = message.claims.filter(
                (c) => (c.native_task === 'binary_mechanistic_consistency' || Boolean(c.research_models?.bionli_biomedbert)) && c.label === 'INCONSISTENT'
              ).length;
              const allEvaluatedPositive =
                !isUngroundedFallback &&
                !isPartiallyGrounded &&
                (!message.contradicted_claim_count || message.contradicted_claim_count === 0) &&
                (!message.unsupported_claim_count || message.unsupported_claim_count === 0) &&
                (!message.conflicting_claim_count || message.conflicting_claim_count === 0) &&
                message.claims.every(
                  (c) =>
                    c.status?.toLowerCase() === 'supported' ||
                    c.label?.toUpperCase() === 'CONSISTENT'
                );

              return (
                <span
                  className={`px-1.5 py-0.2 rounded text-[9px] font-bold border ${canShowGreenVerified
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-300'
                    : message.contradicted_claim_count && message.contradicted_claim_count > 0
                      ? 'bg-rose-50 text-rose-700 border-rose-300'
                      : 'bg-amber-50 text-amber-700 border-amber-300'
                    }`}
                >
                  {isUngroundedFallback
                    ? 'NOT SUPPORTED BY RETRIEVED EVIDENCE'
                    : isPartiallyGrounded
                      ? 'PARTIALLY GROUNDED (MIXED SUPPORT)'
                      : canShowGreenVerified
                        ? 'Claims Verified'
                        : message.contradicted_claim_count && message.contradicted_claim_count > 0
                          ? 'Claims Contradicted'
                          : bioInconsistentCount > 0
                            ? 'BioNLI Inconsistent (Uncalibrated)'
                            : allEvaluatedPositive
                              ? 'CLAIM EVALUATION COMPLETE — UNCALIBRATED'
                              : message.verification_status === 'completed'
                                ? 'EVALUATION COMPLETE — UNVERIFIED'
                                : 'Claims Unverified (Uncalibrated)'}
                </span>
              );
            })()}
          </div>

          <div className="flex items-center gap-2">
            {message.duration_seconds !== undefined && (
              <span className="flex items-center gap-0.5">
                <Clock className="w-3 h-3" />
                <span>{message.duration_seconds}s</span>
              </span>
            )}
            <span>{message.timestamp}</span>
          </div>
        </div>

        {/* Emergency Urgent Safety Alert */}
        {!isUser && message.safety_alert?.is_emergency_urgent && (
          <div className="mb-2.5 p-2.5 rounded-lg bg-rose-50 border border-rose-300 text-rose-950 text-xs flex items-start gap-2 shadow-xs">
            <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-rose-900">URGENT MEDICAL SAFETY NOTICE</div>
              <div className="text-[11px] text-rose-800 leading-relaxed mt-0.5">
                {message.safety_alert.message}
              </div>
            </div>
          </div>
        )}

        {/* Ungrounded AI Fallback Warning Banner */}
        {!isUser && isUngroundedFallback && message.pipeline_status !== 'llm_only' && (
          <div className="mb-2.5 p-3 rounded-lg bg-amber-50 border-2 border-amber-300 text-amber-950 text-xs flex items-start gap-2 shadow-xs">
            <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="font-extrabold tracking-wide text-amber-900">
                AI-GENERATED — NOT SUPPORTED BY RETRIEVED EVIDENCE
              </div>
              <div className="text-[11px] text-amber-900 leading-relaxed">
                The available Evidentara sources did not provide sufficient relevant information. This response was
                generated using the language model's general knowledge and has not been verified against retrieved
                evidence.
              </div>
              <div className="flex flex-wrap gap-1.5 pt-1 text-[10px]">
                <span className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 font-semibold text-amber-900">
                  Citations: None
                </span>
                <span className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 font-semibold text-amber-900">
                  {message.calibration_status || 'not_calibrated'}
                </span>
                {message.evidence_coverage?.reason && (
                  <span className="px-1.5 py-0.5 rounded bg-white/80 border border-amber-200 text-amber-900">
                    {message.evidence_coverage.reason}
                  </span>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Partial Evidence Warning Banner */}
        {!isUser && isPartiallyGrounded && (
          <div className="mb-2.5 p-2.5 rounded-lg bg-amber-50 border border-amber-300 text-amber-950 text-xs flex items-start gap-2 shadow-xs">
            <Info className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-amber-900">
                PARTIALLY GROUNDED — INCOMPLETE EVIDENCE COVERAGE
              </div>
              <div className="text-[11px] text-amber-900 leading-relaxed mt-0.5">
                {message.evidence_coverage?.reason ||
                  'Retrieved sources cover only part of the inquiry. Evidence-supported facts and unverified AI general-knowledge context are separated below.'}
              </div>
            </div>
          </div>
        )}

        {/* Insufficient Evidence Abstention Banner */}
        {!isUser && isAbstention && (
          <div className="mb-2.5 p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 text-xs flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold">Knowledge Base Abstention</div>
              <div className="text-[11px] text-amber-800 leading-relaxed mt-0.5">
                The retrieved passages do not provide adequate evidence to answer this inquiry with medical confidence.
                To prevent hallucination, the system abstains from generating unsupported clinical claims.
              </div>
            </div>
          </div>
        )}

        {/* Message Content */}
        {!isUser && isPartiallyGrounded && (message.grounded_answer || message.ungrounded_supplement) ? (
          <div className="space-y-3 text-sm leading-relaxed select-text">
            {message.grounded_answer && (
              <div className="p-3 rounded-lg bg-slate-50/90 border border-indigo-200/80 space-y-1.5">
                <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-indigo-800">
                  <span className="px-1.5 py-0.5 rounded bg-indigo-100 border border-indigo-200">
                    Evidence-Supported Information
                  </span>
                </div>
                <div className="whitespace-pre-wrap">{renderFormattedContent(message.grounded_answer)}</div>
              </div>
            )}

            {message.ungrounded_supplement && (
              <>
                <div className="border-t-2 border-dashed border-amber-300" />
                <div className="p-3 rounded-lg bg-amber-50/70 border border-amber-300 space-y-1.5">
                  <div className="flex items-center flex-wrap gap-1.5 text-[10px] font-bold uppercase tracking-wider text-amber-900">
                    <span className="px-1.5 py-0.5 rounded bg-amber-200/80 border border-amber-400">
                      AI-Generated — Not Supported by Retrieved Evidence
                    </span>
                    <span className="text-[10px] font-normal normal-case text-amber-800">
                      (General LLM Knowledge Only • No Retrieved Citations)
                    </span>
                  </div>
                  <div className="whitespace-pre-wrap text-slate-800">{message.ungrounded_supplement}</div>
                </div>
              </>
            )}
          </div>
        ) : (
          <div className="text-sm leading-relaxed whitespace-pre-wrap select-text">
            {isUngroundedFallback ? message.content : renderFormattedContent(message.content)}
          </div>
        )}

        {/* Grounding, NLI Status, and Conditional Direct-LLM Safety Notice */}
        {!isUser && !message.isError && (() => {
          const isDirectLlmWithoutRetrieval = message.pipeline_status === 'llm_only';
          const activeNliNotice =
            'Medical and Biomedical claim-level NLI evaluation is active. Model outputs remain uncalibrated and do not constitute calibrated evidence verification.';
          const displayNotice = isDirectLlmWithoutRetrieval
            ? message.disclaimer ||
              'Notice: This response was generated directly by the configured LLM WITHOUT external evidence retrieval or domain-specific NLI evaluation.'
            : isUngroundedFallback
              ? 'No sufficiently relevant evidence was retrieved; local NLI did NOT evaluate claims against unrelated sources.'
              : message.disclaimer &&
                  !message.disclaimer.includes('scheduled for Phase 5') &&
                  !message.disclaimer.includes('WITHOUT external evidence retrieval') &&
                  !message.disclaimer.includes('Phase 1')
                ? message.disclaimer
                : activeNliNotice;

          return (
            <div
              className={`mt-3 p-2 rounded-md border text-[11px] flex items-start gap-1.5 ${
                isDirectLlmWithoutRetrieval || isUngroundedFallback || isPartiallyGrounded
                  ? 'bg-amber-50/80 border-amber-200/80 text-amber-900'
                  : 'bg-slate-50 border-slate-200/80 text-slate-700'
              }`}
            >
              <ShieldAlert
                className={`w-3.5 h-3.5 shrink-0 mt-0.5 ${
                  isDirectLlmWithoutRetrieval || isUngroundedFallback || isPartiallyGrounded
                    ? 'text-amber-600'
                    : 'text-indigo-600'
                }`}
              />
              <span>{displayNotice}</span>
            </div>
          );
        })()}

        {/* Generation Provenance vs. Local NLI Separation */}
        {!isUser && !message.isError && message.generation_metadata && (
          <div className="mt-2.5 px-2.5 py-1.5 rounded-md bg-slate-50/90 border border-slate-200/80 text-[10px] text-slate-600 flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              <strong className="text-slate-700">Generated by:</strong>{' '}
              {formatProviderLabel(message.generation_metadata.provider)} (
              <code className="font-mono">{message.generation_metadata.model}</code>)
            </span>
            <span>
              <strong className="text-slate-700">Fallback:</strong>{' '}
              {message.generation_metadata.fallback_used
                ? `Yes (Attempt ${message.generation_metadata.attempt_count})`
                : 'No'}
            </span>
            <span>
              <strong className="text-slate-700">Verified by:</strong>{' '}
              {isUngroundedFallback ? 'Skipped (No Relevant Evidence)' : localVerifierLabel}
            </span>
          </div>
        )}

        {/* Evidence Coverage Notice Banner (separate from clinical contradictions) */}
        {!isUser && evidenceMetaClaims.length > 0 && (
          <div className="mt-3 p-2.5 rounded-lg bg-slate-50 border border-slate-200 text-slate-800 text-xs flex items-start gap-2 shadow-xs">
            <Info className="w-4 h-4 text-slate-600 shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold text-slate-800">
                Evidence coverage limitation ({evidenceMetaClaims.length}{' '}
                {evidenceMetaClaims.length === 1 ? 'notice' : 'notices'})
              </div>
              <div className="text-[11px] text-slate-600 leading-relaxed mt-0.5">
                Evidence coverage limitation: Retrieved passages do not provide sufficient information to address or compare all aspects of the query.
              </div>
            </div>
          </div>
        )}

        {/* Contradiction Alert Banner */}
        {!isUser && message.contradicted_claim_count !== undefined && message.contradicted_claim_count > 0 && (
          <div className="mt-3 p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-900 text-xs flex items-start gap-2 shadow-xs">
            <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold text-rose-800">
                Evidence Contradiction Alert ({message.contradicted_claim_count} {message.contradicted_claim_count === 1 ? 'claim' : 'claims'} contradicted)
              </div>
              <div className="text-[11px] text-rose-700 leading-relaxed mt-0.5">
                One or more assertions in this response are directly contradicted by the retrieved evidence sources.
                Do not make clinical decisions based on unverified or contradictory statements.
              </div>
            </div>
          </div>
        )}

        {/* Evidence Sources Panel */}
        {!isUser && !message.isError && (
          <SourcePanel
            domain={message.domain}
            sources={message.sources}
            claims={message.claims}
            pipelineStatus={message.pipeline_status}
            answerSupportStatus={message.answer_support_status}
            evidenceVerified={message.evidence_verified}
            verificationStatus={message.verification_status}
            retrievalStatus={message.retrieval_status}
            decisionReason={message.decision_reason}
            researchModels={message.research_models}
            unsupportedCount={message.unsupported_claim_count}
            contradictedCount={message.contradicted_claim_count}
            conflictingCount={message.conflicting_claim_count}
          />
        )}

        {/* Copy Button */}
        {!isUser && (
          <div className="flex justify-end mt-2 pt-1 border-t border-slate-100">
            <button
              onClick={handleCopy}
              className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-600 focus:outline-none transition-colors"
              title="Copy message"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-emerald-600" />
                  <span className="text-emerald-600 font-medium">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        )}
      </div>

      {isUser && (
        <div className="w-8 h-8 rounded-full bg-indigo-600 text-white flex items-center justify-center shrink-0 shadow-sm mt-1">
          <User className="w-4 h-4" />
        </div>
      )}
    </div>
  );
};
