import { DomainType } from './chat';

export type RetrievalMethodType = 'bm25' | 'dense' | 'hybrid';

export interface RetrievedEvidenceItem {
  chunk_id: string;
  document_id: string;
  domain: 'medical' | 'biomedical' | string;
  rank: number;
  score: number;
  title: string;
  snippet: string;
  source_name: string;
  source_url: string;
  pmid?: string | null;
  method: string;
  bm25_score?: number | null;
  dense_score?: number | null;
  interleaved_rank?: number | null;
}

export interface RetrieveRequestPayload {
  query: string;
  domain: DomainType;
  method: RetrievalMethodType;
  top_k: number;
}

export interface RetrieveResponsePayload {
  query: string;
  domain: string;
  method: string;
  results: RetrievedEvidenceItem[];
  total_results: number;
  duration_seconds: number;
  index_status: string;
  status: string;
  notice: string;
}

export interface DomainStatusDetail {
  domain: string;
  is_built: boolean;
  is_loaded: boolean;
  chunk_count: number;
  document_count: number;
  embedding_model: string;
  index_date: string;
  manifest_valid: boolean;
  index_path: string;
}

export interface RetrievalStatusResponse {
  status: string;
  active_device: string;
  medical: DomainStatusDetail;
  biomedical: DomainStatusDetail;
}
