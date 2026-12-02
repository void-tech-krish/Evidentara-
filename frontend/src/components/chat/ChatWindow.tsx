import React, { useEffect, useRef } from 'react';
import { ChatMessage } from '../../types/chat';
import { MessageBubble } from './MessageBubble';
import { Loader } from '../common/Loader';
import { Stethoscope, Dna, Bot } from 'lucide-react';

interface ChatWindowProps {
  messages: ChatMessage[];
  isLoading: boolean;
  onSelectPrompt?: (text: string) => void;
}

export const ChatWindow: React.FC<ChatWindowProps> = ({ messages, isLoading, onSelectPrompt }) => {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  if (messages.length === 0) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center p-8 text-center bg-white rounded-xl border border-slate-200 shadow-sm">
        <div className="w-14 h-14 rounded-2xl bg-indigo-50 border border-indigo-100 flex items-center justify-center text-indigo-600 mb-4 shadow-sm">
          <Bot className="w-7 h-7" />
        </div>
        <h3 className="text-base font-bold text-slate-900 tracking-tight">Evidentara Domain Research Chat</h3>
        <p className="text-xs text-slate-500 max-w-md mt-1 leading-relaxed">
          Select a domain (Medical AI or Biomedical AI) above and enter a clinical or molecular question. The inquiry
          will be grounded by specialized system prompts and evidence-backed citations using the configured external
          LLM API pool.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-6 max-w-lg w-full text-left">
          <div
            onClick={() =>
              onSelectPrompt?.('What are the classical clinical manifestations of acute myocardial infarction?')
            }
            className="p-3.5 rounded-lg border border-blue-200 bg-blue-50/50 hover:bg-blue-50 cursor-pointer transition-colors text-xs text-slate-700"
          >
            <div className="font-semibold text-blue-900 flex items-center gap-1.5 mb-1">
              <Stethoscope className="w-3.5 h-3.5 text-blue-600" />
              <span>Medical AI Inquiry</span>
            </div>
            <p className="text-slate-600 text-[11px]">
              "What are the classical clinical manifestations of acute myocardial infarction?"
            </p>
          </div>

          <div
            onClick={() =>
              onSelectPrompt?.('How does the p53 tumor suppressor pathway induce cell cycle arrest and apoptosis?')
            }
            className="p-3.5 rounded-lg border border-emerald-200 bg-emerald-50/50 hover:bg-emerald-50 cursor-pointer transition-colors text-xs text-slate-700"
          >
            <div className="font-semibold text-emerald-900 flex items-center gap-1.5 mb-1">
              <Dna className="w-3.5 h-3.5 text-emerald-600" />
              <span>Biomedical AI Inquiry</span>
            </div>
            <p className="text-slate-600 text-[11px]">
              "How does the p53 tumor suppressor pathway induce cell cycle arrest and apoptosis?"
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 py-2 bg-white rounded-xl border border-slate-200 shadow-sm min-h-[420px]">
      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}

      {isLoading && (
        <div className="flex items-center gap-2 text-slate-400 py-3 pl-2">
          <Loader size="sm" label="Retrieving evidence, generating response, and running local NLI verification..." />
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
};
