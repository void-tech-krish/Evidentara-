import React from 'react';
import {
  MessageSquare,
  Route,
  Search,
  Filter,
  Cpu,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';

interface WorkflowStep {
  number: string;
  title: string;
  description: string;
  subtext: string;
  icon: React.ElementType;
  color: string;
  gradient: string;
}

const WORKFLOW_STEPS: WorkflowStep[] = [
  {
    number: '01',
    title: 'User Query',
    description: 'Clinical question or biomedical mechanism inquiry',
    subtext: 'Input Sanitization & Normalization',
    icon: MessageSquare,
    color: 'text-sky-500',
    gradient: 'from-sky-500/20 to-blue-500/10 border-sky-400/30',
  },
  {
    number: '02',
    title: 'Domain Routing',
    description: 'Medical clinical vs. Biomedical molecular classification',
    subtext: 'Intent Classifier / Keyword & Semantic Route',
    icon: Route,
    color: 'text-indigo-500',
    gradient: 'from-indigo-500/20 to-purple-500/10 border-indigo-400/30',
  },
  {
    number: '03',
    title: 'Hybrid Retrieval',
    description: 'BM25 Okapi sparse search + FAISS dense embeddings',
    subtext: 'Top-k candidates across NIH / PubMed corpora',
    icon: Search,
    color: 'text-teal-500',
    gradient: 'from-teal-500/20 to-emerald-500/10 border-teal-400/30',
  },
  {
    number: '04',
    title: 'Cross-Encoder Rerank',
    description: 'Reciprocal Rank Fusion + Cross-Encoder relevance score',
    subtext: 'Deep passage-level semantic alignment',
    icon: Filter,
    color: 'text-amber-500',
    gradient: 'from-amber-500/20 to-orange-500/10 border-amber-400/30',
  },
  {
    number: '05',
    title: 'Answer Generation',
    description: 'Multi-provider external LLM with grounded domain context',
    subtext: '7-provider API failover pool with citations',
    icon: Cpu,
    color: 'text-violet-500',
    gradient: 'from-violet-500/20 to-fuchsia-500/10 border-violet-400/30',
  },
  {
    number: '06',
    title: 'Claim NLI Verification',
    description: 'ModernBERT-MedNLI & BioNLI-BiomedBERT verification',
    subtext: 'Applicability-aware factual entailment audit',
    icon: ShieldCheck,
    color: 'text-emerald-500',
    gradient: 'from-emerald-500/20 to-teal-500/10 border-emerald-400/30',
  },
];

export const RAGWorkflow: React.FC = () => {
  return (
    <div className="rounded-2xl sci-card p-6 md:p-8 space-y-6 relative overflow-hidden">
      {/* Background radial accent */}
      <div className="absolute top-0 right-0 w-96 h-96 bg-cyan-500/5 rounded-full blur-3xl pointer-events-none" />

      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 border border-cyan-400/30 mb-2">
            <Sparkles className="w-3 h-3" />
            <span>End-to-End Pipeline</span>
          </div>
          <h3 className="text-lg md:text-xl font-bold text-[var(--text-primary)] tracking-tight">
            Dual-Domain RAG & Verification Architecture
          </h3>
          <p className="text-xs md:text-sm text-[var(--text-muted)] mt-1">
            How user questions traverse domain classification, hybrid retrieval, answer synthesis, and claim-level NLI verification.
          </p>
        </div>
      </div>

      {/* Workflow Steps Grid / Flow */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3 pt-2">
        {WORKFLOW_STEPS.map((step) => {
          const Icon = step.icon;
          return (
            <div
              key={step.number}
              className={`rounded-xl p-4 bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] flex flex-col justify-between relative group hover:border-[var(--border-accent)] transition-all duration-200 hover:-translate-y-1 hover:shadow-md`}
            >
              <div>
                {/* Step number badge & icon */}
                <div className="flex items-center justify-between mb-3">
                  <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-[var(--bg-surface)] text-[var(--text-muted)] border border-[var(--border-subtle)]">
                    STEP {step.number}
                  </span>
                  <div className={`p-2 rounded-lg bg-[var(--bg-surface)] ${step.color} border border-[var(--border-subtle)]`}>
                    <Icon className="w-4 h-4" />
                  </div>
                </div>

                {/* Step title */}
                <h4 className="text-sm font-bold text-[var(--text-primary)] mb-1">
                  {step.title}
                </h4>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-2">
                  {step.description}
                </p>
              </div>

              {/* Subtext info */}
              <div className="pt-2 border-t border-[var(--border-subtle)]">
                <span className="text-[10px] text-[var(--text-muted)] block truncate">
                  {step.subtext}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
