import React, { useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';
import { useChat } from '../hooks/useChat';
import { DomainSelector } from '../components/chat/DomainSelector';
import { ChatWindow } from '../components/chat/ChatWindow';
import { ChatInput } from '../components/chat/ChatInput';
import { ErrorMessage } from '../components/common/ErrorMessage';
import { Trash2, Info } from 'lucide-react';
import { useSystemStatus } from '../hooks/useSystemStatus';
import { DomainType } from '../types/chat';

export const AIChat: React.FC = () => {
  const { messages, isLoading, error, activeDomain, setActiveDomain, sendMessage, clearChat } = useChat();
  const {
    isGenerationReady,
    primaryProvider,
    systemStatus,
  } = useSystemStatus();
  const primaryProviderEntry = systemStatus?.llm_generation?.providers?.find(
    (p) => p.provider === primaryProvider
  );
  const location = useLocation();
  const initialPromptProcessed = useRef(false);

  useEffect(() => {
    const state = location.state as { prompt?: string; domain?: DomainType } | null;
    if (state?.prompt && !initialPromptProcessed.current) {
      initialPromptProcessed.current = true;
      if (state.domain) {
        setActiveDomain(state.domain);
      }
      sendMessage(state.prompt, state.domain);
      window.history.replaceState({}, document.title);
    }
  }, [location.state, sendMessage, setActiveDomain]);

  return (
    <div className="max-w-5xl mx-auto flex flex-col h-[calc(100vh-10rem)] min-h-[580px] space-y-3">
      {/* Top Banner Notice */}
      <div className="bg-indigo-50/60 border border-indigo-100 rounded-lg px-4 py-2 text-xs text-indigo-900 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Info className="w-4 h-4 text-indigo-600 shrink-0" />
          <span>
            Primary Provider:{' '}
            <strong>
              {primaryProviderEntry?.display_name || primaryProvider} (
              {primaryProviderEntry?.model || systemStatus?.configured_model || 'configured'})
            </strong>{' '}
            via FastAPI backend • Local Grounded RAG + Cross-Encoder Reranking • Local Medical &amp; Biomedical NLI Verification Active (Uncalibrated)
          </span>
        </div>
        <span className="text-[10px] font-mono font-bold uppercase tracking-wider text-indigo-600 bg-indigo-100/80 px-2 py-0.5 rounded">
          {activeDomain}
        </span>
      </div>

      {/* Chat Top Controls */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 shrink-0">
        <div className="flex-1">
          <DomainSelector activeDomain={activeDomain} onChange={setActiveDomain} disabled={isLoading} />
        </div>

        <div className="flex items-center justify-end gap-2 shrink-0">
          {messages.length > 0 && (
            <button
              onClick={clearChat}
              disabled={isLoading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-slate-600 hover:text-slate-900 bg-white border border-slate-200 hover:bg-slate-50 transition-colors shadow-sm disabled:opacity-50"
              title="Clear chat history"
            >
              <Trash2 className="w-3.5 h-3.5 text-slate-400" />
              <span>Clear Chat</span>
            </button>
          )}
        </div>
      </div>

      {/* Offline Warnings */}
      {!isGenerationReady && (
        <div className="shrink-0">
          <ErrorMessage
            message="No configured external LLM generation provider is ready. Configure a backend API key (Gemini, Groq, OpenRouter, Z.ai, Cohere, Cloudflare, or NVIDIA NIM) in backend/.env."
          />
        </div>
      )}

      {error && (
        <div className="shrink-0">
          <ErrorMessage message={error} />
        </div>
      )}

      {/* Main Chat Scroll Container */}
      <ChatWindow
        messages={messages}
        isLoading={isLoading}
        onSelectPrompt={(prompt) => sendMessage(prompt, activeDomain)}
      />

      {/* Input Area */}
      <div className="shrink-0">
        <ChatInput
          onSend={(text) => sendMessage(text, activeDomain)}
          isLoading={isLoading}
          disabled={!isGenerationReady}
          activeDomain={activeDomain}
        />
      </div>
    </div>
  );
};
