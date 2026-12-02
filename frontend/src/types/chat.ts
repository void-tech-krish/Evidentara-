export type DomainType = 'medical' | 'biomedical' | 'mixed';

export interface SourceItem {
  source_id: string;
  domain: DomainType | string;
  title: string;
  source_url: string;
  pmid?: string | null;
  chunk_id: string;
  document_id: string;
  reranker_score?: number | null;
  snippet: string;
  cited?: boolean;
  retrieved_not_used?: boolean;
}

export interface EvidenceCoverage {
  relevant_evidence_found?: boolean;
  evidence_sufficient?: boolean;
  coverage_mode?: string;
  covered_aspects?: string[];
  missing_aspects?: string[];
  is_emergency_urgent?: boolean;
  emergency_triggers?: string[];
  reason?: string;
}

export interface SafetyAlert {
  is_emergency_urgent: boolean;
  triggers?: string[];
  message: string;
}

export type ClaimVerificationStatus =
  | 'supported'
  | 'contradicted'
  | 'insufficient_evidence'
  | 'conflicting_evidence'
  | 'not_evaluated'
  | 'low_confidence'
  | 'model_unavailable';

export interface BioNLIResearchResult {
  enabled: boolean;
  model_name: string;
  native_task: 'binary_mechanistic_consistency' | string;
  label: 'CONSISTENT' | 'INCONSISTENT' | 'NOT_EVALUATED' | string;
  raw_logits: number[];
  uncalibrated_probabilities: Record<string, number>;
  calibrated: boolean;
  calibration_status: string;
  status?: string;
  latency_ms?: number | null;
  source_id?: string;
  pmid?: string | null;
}

export interface EvidenceSourceEvaluation {
  source_id: string;
  domain?: string;
  title?: string;
  pmid?: string | null;
  label: string;
  raw_score?: number | null;
  confidence?: number | null;
  probabilities?: Record<string, number> | null;
  raw_logits?: Record<string, number> | number[] | null;
  calibrated?: boolean;
  calibration_status?: string;
  model_name?: string;
  native_task?: string | null;
  latency_ms?: number | null;
  status?: string;
  snippet?: string;
  research_models?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  applicability_category?: string | null;
  applicability_status?: string | null;
  applicability_reason?: string;
  context_adequacy?: Record<string, unknown>;
  evidence_provenance?: Array<{
    source_id?: string;
    source_ids?: string[];
    aggregated_chunk_ids?: string[];
    parent_doc_id?: string;
    pmid?: string | null;
    source_url?: string;
    aggregation_applied?: boolean;
    aggregation_mode?: string;
  }>;
}

export interface ClaimItem {
  claim_id: string;
  claim_text: string;
  source_ids: string[];
  invalid_source_ids?: string[];
  domain?: string;
  label: string;
  status: ClaimVerificationStatus | string;
  confidence?: number | null;
  raw_score?: number | null;
  probabilities?: Record<string, number> | null;
  raw_logits?: Record<string, number> | number[] | null;
  calibrated?: boolean;
  calibration_status?: string;
  model_name?: string;
  native_task?: string | null;
  latency_ms?: number | null;
  evidence_sources?: EvidenceSourceEvaluation[];
  contradicting_sources?: string[];
  research_models?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  applicability_category?: string | null;
  applicability_status?: string | null;
  applicability_reason?: string;
  context_adequacy?: Record<string, unknown>;
  evidence_provenance?: Array<{
    source_id?: string;
    source_ids?: string[];
    aggregated_chunk_ids?: string[];
    parent_doc_id?: string;
    pmid?: string | null;
    source_url?: string;
    aggregation_applied?: boolean;
    aggregation_mode?: string;
  }>;
}

export interface GenerationMetadata {
  provider: string;
  model: string;
  request_id?: string;
  timestamp?: string;
  domain?: string;
  primary_provider?: string;
  fallback_used: boolean;
  fallback_sequence?: string[];
  attempt_count: number;
  latency_ms: number;
  input_tokens?: number | null;
  output_tokens?: number | null;
  retry_outcome?: string;
  error_category?: string | null;
  evidence_ids?: string[];
  omitted_evidence_ids?: string[];
  prompt_version?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  domain?: DomainType;
  timestamp: string;
  duration_seconds?: number;
  model?: string;
  isError?: boolean;
  evidence_verified?: boolean;
  verification_status?: string;
  retrieval_status?: string;
  sources?: SourceItem[];
  cited_source_ids?: string[];
  claims?: ClaimItem[];
  unsupported_claim_count?: number;
  contradicted_claim_count?: number;
  conflicting_claim_count?: number;
  decision_reason?: string;
  research_models?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  pipeline_status?: string;
  answer_support_status?: string;
  calibrated?: boolean;
  calibration_status?: string;
  confidence?: number | null;
  evidence_coverage?: EvidenceCoverage;
  citations?: Array<{
    source_id: string;
    title?: string;
    domain?: string;
    pmid?: string | null;
    source_url?: string;
  }>;
  grounded_answer?: string | null;
  ungrounded_supplement?: string | null;
  safety_alert?: SafetyAlert | null;
  generation_metadata?: GenerationMetadata | null;
  disclaimer?: string;
}

export interface ChatRequestPayload {
  question: string;
  domain: DomainType;
  enable_rag?: boolean;
  enable_verification?: boolean;
  retrieval_method?: string;
  top_k?: number;
}

export interface ChatResponsePayload {
  question: string;
  domain: DomainType | string;
  model: string;
  answer: string;
  sources: SourceItem[];
  cited_source_ids?: string[];
  claims?: ClaimItem[];
  unsupported_claim_count?: number;
  contradicted_claim_count?: number;
  conflicting_claim_count?: number;
  decision_reason?: string;
  research_models?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  evidence_verified: boolean;
  verification_status: string;
  retrieval_status: string;
  pipeline_status: string;
  answer_support_status?: string;
  calibrated?: boolean;
  calibration_status?: string;
  confidence?: number | null;
  evidence_coverage?: EvidenceCoverage;
  citations?: Array<{
    source_id: string;
    title?: string;
    domain?: string;
    pmid?: string | null;
    source_url?: string;
  }>;
  grounded_answer?: string | null;
  ungrounded_supplement?: string | null;
  safety_alert?: SafetyAlert | null;
  generation_metadata?: GenerationMetadata | null;
  status: string;
  duration_seconds: number;
  disclaimer: string;
}

export interface VerificationRequestPayload {
  answer: string;
  domain?: DomainType | string;
  sources?: SourceItem[] | Array<Record<string, unknown>>;
}

export interface VerificationResponsePayload {
  evidence_verified: boolean;
  verification_status: string;
  claims: ClaimItem[];
  total_claims: number;
  supported_claim_count: number;
  unsupported_claim_count: number;
  contradicted_claim_count: number;
  conflicting_claim_count: number;
  not_evaluated_count: number;
  decision_reason: string;
  research_models?: {
    bionli_biomedbert?: BioNLIResearchResult;
    [key: string]: unknown;
  };
  audit_trail?: Array<Record<string, unknown>>;
  duration_seconds?: number;
}

export interface VerificationModelsStatusPayload {
  active_backend: string;
  active_backends?: {
    medical: string;
    biomedical: string;
  };
  device: string;
  devices?: {
    medical: string;
    biomedical: string;
  };
  calibration_required: boolean;
  calibration_status?: string;
  models: {
    medical: Record<string, unknown>;
    medical_heuristic?: Record<string, unknown>;
    biomedical: Record<string, unknown>;
    biomedical_heuristic?: Record<string, unknown>;
  };
}
