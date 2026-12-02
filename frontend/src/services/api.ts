import axios, { AxiosError } from 'axios';
import {
  ChatRequestPayload,
  ChatResponsePayload,
  DomainType,
  SourceItem,
  VerificationModelsStatusPayload,
  VerificationRequestPayload,
  VerificationResponsePayload,
} from '../types/chat';
import {
  HealthStatus,
  LLMGenerationSummary,
  ModelsStatus,
  SystemStatusResponse,
} from '../types/system';
import {
  RetrieveRequestPayload,
  RetrieveResponsePayload,
  RetrievalStatusResponse,
  RetrievalMethodType,
} from '../types/retrieval';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api/v1';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 185000, // 185 seconds to accommodate local LLM inference on consumer GPUs
  headers: {
    'Content-Type': 'application/json',
  },
});

export const api = {
  /**
   * Check backend operational health.
   */
  async getHealth(): Promise<HealthStatus> {
    const response = await apiClient.get<HealthStatus>('/health');
    return response.data;
  },

  /**
   * Fetch configured external LLM provider models.
   */
  async getModels(): Promise<ModelsStatus> {
    const response = await apiClient.get<ModelsStatus>('/models');
    return response.data;
  },

  /**
   * Fetch complete end-to-end system status.
   */
  async getSystemStatus(): Promise<SystemStatusResponse> {
    const response = await apiClient.get<SystemStatusResponse>('/status');
    return response.data;
  },

  /**
   * Submit domain-routed question for inference.
   */
  async sendChatMessage(
    question: string,
    domain: DomainType = 'medical',
    enable_rag: boolean = true,
    enable_verification: boolean = true,
    retrieval_method: string = 'hybrid',
    top_k: number = 5
  ): Promise<ChatResponsePayload> {
    try {
      const payload: ChatRequestPayload = {
        question: question.trim(),
        domain,
        enable_rag,
        enable_verification,
        retrieval_method,
        top_k,
      };
      const response = await apiClient.post<ChatResponsePayload>('/chat', payload);
      return response.data;
    } catch (err: unknown) {
      if (err instanceof AxiosError) {
        const respData = err.response?.data as
          | { detail?: unknown; error?: { message?: string } }
          | undefined;
        if (respData?.error?.message) {
          throw new Error(respData.error.message);
        }
        if (typeof respData?.detail === 'string') {
          throw new Error(respData.detail);
        }
        if (err.message) {
          throw new Error(`API Connection Failed: ${err.message}`);
        }
      }
      throw new Error('An unexpected error occurred while communicating with the Evidentara backend.');
    }
  },

  /**
   * Direct claim-level evidence verification endpoint.
   */
  async verifyClaims(
    answer: string,
    domain: DomainType = 'medical',
    sources: SourceItem[] = []
  ): Promise<VerificationResponsePayload> {
    try {
      const payload: VerificationRequestPayload = {
        answer: answer.trim(),
        domain,
        sources,
      };
      const response = await apiClient.post<VerificationResponsePayload>('/verify', payload);
      return response.data;
    } catch (err: unknown) {
      if (err instanceof AxiosError && err.response?.data?.detail) {
        throw new Error(err.response.data.detail);
      } else if (err instanceof AxiosError && err.message) {
        throw new Error(`Verification Failed: ${err.message}`);
      }
      throw new Error('An unexpected error occurred while executing claim verification.');
    }
  },

  /**
   * Fetch verification models runtime status and active backends.
   */
  async getVerificationModelsStatus(): Promise<VerificationModelsStatusPayload> {
    const response = await apiClient.get<VerificationModelsStatusPayload>('/verification/models');
    return response.data;
  },

  /**
   * Fetch sanitized multi-provider LLM configuration and circuit status.
   */
  async getLLMProvidersStatus(): Promise<LLMGenerationSummary> {
    const response = await apiClient.get<LLMGenerationSummary>('/llm/providers');
    return response.data;
  },

  /**
   * Fetch retrieval index readiness status.
   */
  async getRetrievalStatus(): Promise<RetrievalStatusResponse> {
    const response = await apiClient.get<RetrievalStatusResponse>('/retrieval/status');
    return response.data;
  },

  /**
   * Search domain-specific evidence chunks using BM25, Dense, or Hybrid retrieval.
   */
  async retrieveEvidence(
    query: string,
    domain: DomainType = 'medical',
    method: RetrievalMethodType = 'hybrid',
    top_k: number = 5
  ): Promise<RetrieveResponsePayload> {
    try {
      const payload: RetrieveRequestPayload = {
        query: query.trim(),
        domain,
        method,
        top_k,
      };
      const response = await apiClient.post<RetrieveResponsePayload>('/retrieve', payload);
      return response.data;
    } catch (err: unknown) {
      if (err instanceof AxiosError && err.response?.data?.detail) {
        throw new Error(err.response.data.detail);
      } else if (err instanceof AxiosError && err.message) {
        throw new Error(`Retrieval Connection Failed: ${err.message}`);
      }
      throw new Error('An unexpected error occurred while executing evidence retrieval.');
    }
  },
};
