import React from 'react';
import {
  Cpu,
  Split,
  CheckCircle2,
  Clock,
  Database,
  Layers,
  Sparkles,
  FileText,
} from 'lucide-react';

export const ResearchOverview: React.FC = () => {
  const roadmapItems = [
    {
      phase: 'Phase 1',
      title: 'Full-Stack Foundation & API Generation',
      status: 'COMPLETED',
      isDone: true,
      desc: 'React + TypeScript frontend, FastAPI backend, and multi-provider external LLM generation architecture.',
    },
    {
      phase: 'Phase 2',
      title: 'Dataset Ingestion & Quality Audit',
      status: 'COMPLETED',
      isDone: true,
      desc: 'MedQuAD clinical corpus (11,596 docs) & BioASQ/PubMed literature (186 prototype / 583 total docs), data leakage prevention.',
    },
    {
      phase: 'Phase 3',
      title: 'Domain-Routed Hybrid Retrieval',
      status: 'COMPLETED',
      isDone: true,
      desc: 'BM25 Okapi sparse search, FAISS dense embeddings, Reciprocal Rank Fusion, and Cross-Encoder reranking.',
    },
    {
      phase: 'Phase 4',
      title: 'Evidence Verification & Abstention',
      status: 'COMPLETED',
      isDone: true,
      desc: 'ModernBERT-MedNLI (clinical entailment) & BioNLI-BiomedBERT (mechanistic consistency), factual entailment scoring, and calibration.',
    },
    {
      phase: 'Phase 5',
      title: 'Applicability-Aware Verification & Acceptance',
      status: 'PHASE 5 COMPLETED',
      isDone: true,
      desc: 'Task applicability classification (6 categories), context adequacy check, parent-doc aggregation, 301 backend tests passed.',
    },
  ];

  return (
    <div className="rounded-2xl sci-card p-6 md:p-8 space-y-8">
      {/* Title & Research Objective */}
      <div>
        <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border border-indigo-400/30 mb-2">
          <Sparkles className="w-3 h-3" />
          <span>Scientific Foundation</span>
        </div>
        <h3 className="text-xl font-bold text-[var(--text-primary)] tracking-tight">
          Research Framework Architecture
        </h3>
        <p className="text-xs md:text-sm text-[var(--text-secondary)] mt-1 max-w-4xl leading-relaxed">
          A Domain-Routed Retrieval-Augmented Generation Framework with Domain-Specific Evidence Verification for
          Reliable Medical and Biomedical Question Answering Using a Shared Large Language Model.
        </p>
      </div>

      {/* Core Architectural Tenets */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-5 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] space-y-2">
          <div className="flex items-center gap-2 font-semibold text-[var(--text-primary)] text-sm">
            <Cpu className="w-4 h-4 text-cyan-500" />
            <span>Multi-Provider External LLM Pool</span>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Evidentara routes generation across seven configurable external LLM providers (Gemini, GroqCloud,
            OpenRouter, Z.ai GLM, Cohere, Cloudflare Workers AI, NVIDIA NIM) with automatic circuit-breaker failover,
            preserving local hardware for retrieval and NLI verification.
          </p>
        </div>

        <div className="p-5 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] space-y-2">
          <div className="flex items-center gap-2 font-semibold text-[var(--text-primary)] text-sm">
            <Split className="w-4 h-4 text-teal-500" />
            <span>Domain-Specific Grounding & NLI</span>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Medical queries require clinical safety and symptom reasoning, whereas Biomedical queries require molecular
            precision. MedNLI and BioNLI models independently verify claims post-generation with applicability-aware
            filtering.
          </p>
        </div>
      </div>

      {/* Verified Models & Corpora Highlights */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)]">
          <div className="flex items-center gap-2 mb-1.5 text-xs font-bold text-[var(--text-primary)]">
            <Database className="w-4 h-4 text-blue-500" />
            <span>MedQuAD Corpus</span>
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            11,596 valid documents & 11,065 clinical reference QA pairs across 12 NIH institutes.
          </p>
        </div>

        <div className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)]">
          <div className="flex items-center gap-2 mb-1.5 text-xs font-bold text-[var(--text-primary)]">
            <FileText className="w-4 h-4 text-teal-500" />
            <span>BioASQ & PubMed</span>
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            Mechanistic literature snippets, full-text parent document context, and molecular QA benchmarks.
          </p>
        </div>

        <div className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)]">
          <div className="flex items-center gap-2 mb-1.5 text-xs font-bold text-[var(--text-primary)]">
            <Layers className="w-4 h-4 text-violet-500" />
            <span>Dual Verifier Suite</span>
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            ModernBERT-MedNLI for clinical entailment; BioNLI-BiomedBERT for mechanistic consistency.
          </p>
        </div>
      </div>

      {/* Roadmap List */}
      <div>
        <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-3">
          Implementation Roadmap & Milestone Acceptance
        </h4>
        <div className="space-y-3">
          {roadmapItems.map((item, idx) => (
            <div
              key={idx}
              className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-colors hover:border-[var(--border-accent)]"
            >
              <div className="flex items-start gap-3">
                <div className="mt-0.5 shrink-0">
                  {item.isDone ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                  ) : (
                    <Clock className="w-4 h-4 text-amber-500" />
                  )}
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-[var(--text-primary)]">{item.phase}:</span>
                    <span className="text-xs font-semibold text-[var(--text-secondary)]">{item.title}</span>
                  </div>
                  <p className="text-xs text-[var(--text-muted)] mt-0.5 leading-relaxed">{item.desc}</p>
                </div>
              </div>
              <span
                className={`text-[10px] font-bold px-2.5 py-1 rounded-full tracking-wide shrink-0 self-start sm:self-center border ${
                  item.isDone
                    ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-400/25'
                    : 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-400/25'
                }`}
              >
                {item.status}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
