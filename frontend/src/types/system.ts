export interface HealthStatus {
  status: string;
  app_name: string;
  version: string;
  environment: string;
}

export interface ModelsStatus {
  models: string[];
  count: number;
  primary_provider: string;
  providers?: LLMProviderStatusEntry[];
}

export interface GpuDiagnostics {
  detected: boolean;
  name: string;
  memory_total_mb: number;
  vram_display: string;
  driver_version?: string;
  device_type: string;
}

export interface MedicalDatasetStats {
  name: string;
  domain: string;
  valid_documents: number;
  total_documents_ingested: number;
  valid_qa_records: number;
  total_qa_ingested: number;
  source_institutes: string;
  license: string;
  status: string;
  coverage_label: string;
}

export interface BiomedicalDatasetStats {
  name: string;
  domain: string;
  prototype_valid_documents: number;
  valid_documents: number;
  total_documents_ingested: number;
  sample_qa_records: number;
  source_literature: string;
  license: string;
  status: string;
  coverage_label: string;
  coverage_disclaimer: string;
}

export interface DatasetStatistics {
  current_phase: string;
  medical: MedicalDatasetStats;
  biomedical: BiomedicalDatasetStats;
}

export interface RagStatusSummary {
  current_phase: string;
  next_phase: string;
  dataset_ingestion: {
    status: string;
    description: string;
  };
  retrieval_system: {
    status: string;
    sparse_retrieval: string;
    dense_retrieval: string;
    reranking: string;
  };
  evidence_verification: {
    status: string;
    medical_nli: string;
    biomedical_nli: string;
    claim_level_verification: boolean;
  };
  active_inference_mode: string;
  evidence_verified: boolean;
}

export interface BioASQSampleQuestion {
  id: string;
  question: string;
  type: string;
  ideal_answer?: string;
  pmid?: string;
  source_dataset: string;
}

export interface SampleDocumentPreview {
  record_id: string;
  domain: string;
  title: string;
  preview: string;
  source_name: string;
  source_url: string;
  license: string;
}

export interface LLMProviderStatusEntry {
  provider: string;
  display_name: string;
  enabled: boolean;
  configured: boolean;
  model: string;
  status: string;
  role: string;
  fallback_position?: number | null;
  circuit_state: string;
  cooldown_remaining_seconds?: number;
  last_error?: string | null;
  is_external?: boolean;
}

export interface LLMGenerationSummary {
  primary_provider: string;
  external_generation_enabled: boolean;
  fallback_enabled: boolean;
  fallback_order: string[];
  configured_providers: string[];
  provider_status: Record<string, string>;
  providers: LLMProviderStatusEntry[];
}

export interface SystemStatusResponse {
  backend_status: string;
  primary_provider: string;
  configured_model: string;
  python_version: string;
  app_name: string;
  environment: string;
  gpu_info?: GpuDiagnostics;
  dataset_statistics?: DatasetStatistics;
  rag_status?: RagStatusSummary;
  biomedical_sample_questions?: BioASQSampleQuestion[];
  sample_documents?: {
    medical?: SampleDocumentPreview[];
    biomedical?: SampleDocumentPreview[];
  };
  llm_generation?: LLMGenerationSummary;
}
