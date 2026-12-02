import { useState, useCallback } from 'react';
import { ChatMessage, DomainType } from '../types/chat';
import { api } from '../services/api';
import { useApp } from '../context/AppContext';

export const useChat = () => {
  const { activeDomain, setActiveDomain } = useApp();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const sendMessage = useCallback(
    async (questionText: string, domainOverride?: DomainType) => {
      const q = questionText.trim();
      if (!q) return;

      const domain = domainOverride || activeDomain;

      const userMessage: ChatMessage = {
        id: `user-${Date.now()}`,
        role: 'user',
        content: q,
        domain,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      setMessages((prev) => [...prev, userMessage]);
      setIsLoading(true);
      setError(null);

      try {
        const response = await api.sendChatMessage(q, domain);

        const aiMessage: ChatMessage = {
          id: `ai-${Date.now()}`,
          role: 'assistant',
          content: response.answer,
          domain: (response.domain as DomainType) || domain,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          duration_seconds: response.duration_seconds,
          model: response.model,
          evidence_verified: response.evidence_verified,
          verification_status: response.verification_status,
          retrieval_status: response.retrieval_status,
          sources: response.sources,
          cited_source_ids: response.cited_source_ids,
          claims: response.claims,
          unsupported_claim_count: response.unsupported_claim_count,
          contradicted_claim_count: response.contradicted_claim_count,
          conflicting_claim_count: response.conflicting_claim_count,
          decision_reason: response.decision_reason,
          research_models: response.research_models,
          pipeline_status: response.pipeline_status,
          answer_support_status: response.answer_support_status,
          calibrated: response.calibrated,
          calibration_status: response.calibration_status,
          confidence: response.confidence,
          evidence_coverage: response.evidence_coverage,
          citations: response.citations,
          grounded_answer: response.grounded_answer,
          ungrounded_supplement: response.ungrounded_supplement,
          safety_alert: response.safety_alert,
          generation_metadata: response.generation_metadata,
          disclaimer: response.disclaimer,
        };

        setMessages((prev) => [...prev, aiMessage]);
      } catch (err: unknown) {
        const errMsg = err instanceof Error ? err.message : 'Inference failed';
        setError(errMsg);

        const errMessage: ChatMessage = {
          id: `err-${Date.now()}`,
          role: 'assistant',
          content: `Error: ${errMsg}`,
          domain,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          isError: true,
        };

        setMessages((prev) => [...prev, errMessage]);
      } finally {
        setIsLoading(false);
      }
    },
    [activeDomain]
  );

  const clearChat = useCallback(() => {
    setMessages([]);
    setError(null);
  }, []);

  return {
    messages,
    isLoading,
    error,
    activeDomain,
    setActiveDomain,
    sendMessage,
    clearChat,
  };
};
