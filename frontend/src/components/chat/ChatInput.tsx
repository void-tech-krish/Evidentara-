import React, { useState, KeyboardEvent, useRef, useEffect } from 'react';
import { Send, Sparkles } from 'lucide-react';
import { Button } from '../common/Button';
import { DomainType } from '../../types/chat';

interface ChatInputProps {
  onSend: (text: string) => void;
  isLoading: boolean;
  disabled?: boolean;
  activeDomain: DomainType;
}

export const ChatInput: React.FC<ChatInputProps> = ({
  onSend,
  isLoading,
  disabled = false,
  activeDomain,
}) => {
  const [text, setText] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Quick sample prompts per domain
  const samplesByDomain: Record<DomainType, string[]> = {
    medical: [
      'What are the primary clinical red flag symptoms in adult acute headache?',
      'What are the diagnostic criteria and initial management steps for Type 2 Diabetes?',
      'How does antibiotic resistance develop in hospital-acquired infections?',
    ],
    biomedical: [
      'How does the p53 tumor suppressor pathway induce cell cycle arrest and apoptosis?',
      'Explain the biochemical mechanism of CRISPR-Cas9 directed double-strand break repair.',
      'What is the catalytic function of telomerase reverse transcriptase (TERT)?',
    ],
    mixed: [
      'Connect the clinical symptoms of acute pancreatitis with pancreatic enzyme zymogen activation.',
      'Explain how sickle cell disease hemoglobin mutation causes microvascular vaso-occlusion.',
      'How does oncogenic EGFR kinase mutation lead to lung adenocarcinoma resistance to gefitinib?',
    ],
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleSend = () => {
    if (!text.trim() || isLoading || disabled) return;
    onSend(text);
    setText('');
  };

  const handleSelectSample = (sample: string) => {
    setText(sample);
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
  };

  // Auto-resize textarea height
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  }, [text]);

  return (
    <div className="space-y-2">
      {/* Quick Sample Prompts */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 text-xs select-none">
        <span className="text-slate-400 font-semibold flex items-center gap-1 shrink-0 text-[11px]">
          <Sparkles className="w-3 h-3 text-amber-500" />
          Samples:
        </span>
        {samplesByDomain[activeDomain].map((sample, idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => handleSelectSample(sample)}
            className="px-2.5 py-1 rounded-full bg-slate-100 hover:bg-slate-200 text-slate-600 hover:text-slate-900 whitespace-nowrap text-[11px] transition-colors border border-slate-200/60"
          >
            {sample.length > 45 ? `${sample.substring(0, 45)}...` : sample}
          </button>
        ))}
      </div>

      {/* Input Textarea and Send Button */}
      <div className="flex items-end gap-2 bg-white rounded-xl border border-slate-300 p-2 shadow-sm focus-within:ring-2 focus-within:ring-indigo-500 focus-within:border-indigo-500">
        <textarea
          ref={textareaRef}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled || isLoading}
          placeholder={`Ask a ${activeDomain} research question... (Press Enter to send, Shift+Enter for new line)`}
          rows={2}
          className="flex-1 resize-none bg-transparent border-0 focus:outline-none p-1.5 text-sm text-slate-800 placeholder:text-slate-400 max-h-40"
        />

        <Button
          type="button"
          onClick={handleSend}
          disabled={!text.trim() || isLoading || disabled}
          isLoading={isLoading}
          variant={activeDomain === 'medical' ? 'medical' : activeDomain === 'biomedical' ? 'biomedical' : 'primary'}
          size="md"
          icon={<Send className="w-4 h-4" />}
        >
          Send
        </Button>
      </div>
    </div>
  );
};
