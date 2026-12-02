import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Dna,
  FlaskConical,
  Send,
  Sparkles,
  CheckCircle2,
  ShieldCheck,
  Atom,
  Microscope,
  FileCode2,
  ArrowRight,
  BookOpen,
  Info,
} from 'lucide-react';

interface BiomedicalDomain {
  title: string;
  subtitle: string;
  badge: string;
  icon: React.ElementType;
  description: string;
  keyTopics: string[];
}

const BIOMEDICAL_DOMAINS: BiomedicalDomain[] = [
  {
    title: 'Genomics & Gene Regulation',
    subtitle: 'CRISPR, Non-Coding RNA & Chromatin',
    badge: 'Genetics',
    icon: Dna,
    description:
      'Molecular mechanisms governing transcription, chromatin remodeling, RNA interference, and precision genome editing.',
    keyTopics: [
      'CRISPR-Cas9 endonuclease targeting & PAM sequence recognition',
      'Long non-coding RNAs (lncRNA) & microRNAs in post-transcriptional control',
      'Topologically Associating Domains (TADs) & enhancer-promoter looping',
    ],
  },
  {
    title: 'Pharmacological Targets & Drug Actions',
    subtitle: 'Receptor Binding, Kinases & Synergies',
    badge: 'Pharmacology',
    icon: FlaskConical,
    description:
      'Biochemical pathways of drug actions, receptor-ligand interactions, allosteric modulation, and combination therapeutics.',
    keyTopics: [
      'Dual pharmacological mechanism of Qsymia (phentermine + topiramate)',
      'G-protein coupled receptor (GPCR) signal transduction cascades',
      'Small-molecule tyrosine kinase inhibitors & resistance mutation bypass',
    ],
  },
  {
    title: 'Cellular Machinery & Vesicle Biology',
    subtitle: 'Exosomes, Proteostasis & Metabolism',
    badge: 'Cell Biology',
    icon: Microscope,
    description:
      'Intracellular signaling, organelle function, vesicle-mediated intercellular communication, and metabolic pathways.',
    keyTopics: [
      'Exosome biogenesis, cargo packaging & intercellular biomarker signaling',
      'Ubiquitin-proteasome system & selective protein degradation',
      'Mitochondrial electron transport chain & reactive oxygen species defense',
    ],
  },
  {
    title: 'Oncology Targets & Immunotherapy',
    subtitle: 'Checkpoint Axis, Microenvironment & CAR-T',
    badge: 'Immunotherapy',
    icon: Atom,
    description:
      'Molecular biology of tumorigenesis, immune evasion checkpoints, biomarker discovery, and targeted biological agents.',
    keyTopics: [
      'Immune checkpoint blockade: PD-1 / PD-L1 and CTLA-4 signaling',
      'Tumor microenvironment metabolic competition & neoantigen presentation',
      'Synthetic lethal interactions (e.g., PARP inhibitors in BRCA-deficient cells)',
    ],
  },
];

const CURATED_BIOMEDICAL_QUERIES = [
  {
    q: 'Which 2 active medications are combined in the Qsymia pill and what are their mechanisms of action?',
    topic: 'Pharmacology',
  },
  {
    q: 'How does Cas9 maintain high discrimination against off-target cleavages in mammalian genome editing?',
    topic: 'CRISPR / Genome Editing',
  },
  {
    q: 'What is the role of Topologically Associating Domains (TADs) in regulating gene expression?',
    topic: 'Chromatin Biology',
  },
  {
    q: 'Describe the biological functions and biomarker utility of extracellular vesicles and exosomes.',
    topic: 'Vesicle Signaling',
  },
  {
    q: 'What are the molecular mechanisms of checkpoint inhibition with anti-PD-1 monoclonal antibodies?',
    topic: 'Immunooncology',
  },
  {
    q: 'How do long non-coding RNAs (lncRNAs) modulate epigenetic transcriptional repression?',
    topic: 'Molecular Genetics',
  },
];

const RESEARCH_PRINCIPLES = [
  {
    title: 'Mechanistic Precision',
    desc: 'Focuses on precise biochemical interactions, receptor affinities, pathway cascades, and molecular nomenclature.',
  },
  {
    title: 'Literature Grounding',
    desc: 'Rooted in peer-reviewed PubMed abstracts, NIH BioASQ benchmarks, and verified biological assertions.',
  },
  {
    title: 'Applicability-Aware Verification',
    desc: 'Claims are audited for biological context adequacy, entity preservation, and mechanistic consistency.',
  },
];

export const BiomedicalAI: React.FC = () => {
  const navigate = useNavigate();
  const [customQuery, setCustomQuery] = useState('');

  const handleLaunchChat = (query: string) => {
    if (!query.trim()) return;
    navigate('/chat', { state: { prompt: query.trim(), domain: 'biomedical' } });
  };

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Hero Banner */}
      <div className="rounded-3xl sci-card p-6 sm:p-8 border border-[var(--border-subtle)] bg-gradient-to-br from-teal-500/10 via-emerald-500/5 to-transparent relative overflow-hidden">
        <div className="relative z-10 flex flex-col sm:flex-row sm:items-center justify-between gap-6">
          <div className="space-y-3">
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-teal-500/15 text-teal-600 dark:text-teal-400 border border-teal-400/30">
              <Dna className="w-3.5 h-3.5 text-teal-500" />
              <span>Biomedical Sciences & Molecular Research</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-black text-[var(--text-primary)] tracking-tight">
              Biomedical Molecular Intelligence
            </h1>
            <p className="text-xs sm:text-sm text-[var(--text-secondary)] max-w-2xl leading-relaxed">
              Explore complex biochemical pathways, genomic structures, pharmacological targets, and peer-reviewed literature grounded by domain-specific natural language verification.
            </p>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-sm shrink-0 flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl bg-teal-600 flex items-center justify-center text-white shadow-md shadow-teal-500/20">
              <ShieldCheck className="w-6 h-6" />
            </div>
            <div>
              <span className="text-[11px] font-bold text-[var(--text-muted)] uppercase block">
                Verification Engine
              </span>
              <span className="text-xs font-bold text-[var(--text-primary)]">
                BioNLI Verification Active
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Free-form Biomedical Query Console */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm sm:text-base font-bold text-[var(--text-primary)] flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-teal-500" />
            <span>Consult Biomedical AI (Scientific Inquiry)</span>
          </h2>
          <span className="text-[10px] font-semibold text-teal-600 dark:text-teal-400 bg-teal-500/10 px-2.5 py-0.5 rounded-full border border-teal-400/25">
            Peer-Level Molecular Precision
          </span>
        </div>
        <p className="text-xs text-[var(--text-secondary)]">
          Inquire about any biochemical pathway, molecular interaction, receptor affinity, or genetic mechanism.
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            value={customQuery}
            onChange={(e) => setCustomQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleLaunchChat(customQuery)}
            placeholder="e.g. What is the molecular mechanism of action of checkpoint inhibitors targeting the PD-1/PD-L1 axis?"
            className="flex-1 px-4 py-2.5 text-xs sm:text-sm bg-[var(--bg-surface-muted)] text-[var(--text-primary)] border border-[var(--border-subtle)] rounded-xl focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-teal-500 placeholder-[var(--text-muted)]"
          />
          <button
            onClick={() => handleLaunchChat(customQuery)}
            disabled={!customQuery.trim()}
            className="inline-flex items-center gap-2 px-5 py-2.5 bg-teal-600 hover:bg-teal-500 text-white rounded-xl text-xs sm:text-sm font-semibold transition-all duration-200 disabled:opacity-50 shadow-md shadow-teal-500/20 shrink-0"
          >
            <span>Ask Biomedical AI</span>
            <Send className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Core Biomedical Research Domains */}
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-teal-500" />
          <h2 className="text-base font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Biomedical Science Specializations
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {BIOMEDICAL_DOMAINS.map((domain) => {
            const Icon = domain.icon;
            return (
              <div
                key={domain.title}
                className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col justify-between hover:shadow-lg transition-all duration-200 hover:-translate-y-0.5"
              >
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <div className="p-2.5 rounded-xl bg-teal-500/10 text-teal-500 border border-teal-400/20">
                      <Icon className="w-5 h-5" />
                    </div>
                    <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-[var(--bg-surface-muted)] text-[var(--text-muted)] border border-[var(--border-subtle)]">
                      {domain.badge}
                    </span>
                  </div>

                  <h3 className="text-base font-bold text-[var(--text-primary)] mb-1">
                    {domain.title}
                  </h3>
                  <p className="text-xs text-[var(--text-muted)] font-medium mb-3">
                    {domain.subtitle}
                  </p>
                  <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
                    {domain.description}
                  </p>

                  <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
                    {domain.keyTopics.map((topic, i) => (
                      <div key={i} className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                        <CheckCircle2 className="w-3.5 h-3.5 text-teal-500 mt-0.5 shrink-0" />
                        <span className="leading-snug">{topic}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Curated Biomedical Research Questions */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FileCode2 className="w-4 h-4 text-teal-500" />
            <h2 className="text-sm sm:text-base font-bold text-[var(--text-primary)]">
              Curated Scientific Benchmark Questions
            </h2>
          </div>
          <span className="text-xs text-[var(--text-muted)]">Click any question to run prompt</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {CURATED_BIOMEDICAL_QUERIES.map((item, idx) => (
            <button
              key={idx}
              onClick={() => handleLaunchChat(item.q)}
              className="text-left p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] hover:border-teal-400/40 hover:bg-[var(--bg-surface)] transition-all duration-200 text-xs flex items-center justify-between gap-3 group"
            >
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-teal-500 block mb-1">
                  {item.topic}
                </span>
                <span className="font-semibold text-[var(--text-primary)] group-hover:text-teal-500 transition-colors">
                  {item.q}
                </span>
              </div>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-teal-500 group-hover:translate-x-0.5 transition-all shrink-0" />
            </button>
          ))}
        </div>
      </div>

      {/* Scientific Research & Verification Tenets */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-teal-500" />
          <h2 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Biomedical Evidence & Verification Standards
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          {RESEARCH_PRINCIPLES.map((principle, idx) => (
            <div
              key={idx}
              className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] space-y-1.5"
            >
              <h4 className="text-xs font-bold text-[var(--text-primary)]">
                {principle.title}
              </h4>
              <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                {principle.desc}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Scientific Literature Note */}
      <div className="p-4 rounded-2xl bg-teal-500/10 border border-teal-400/30 text-teal-950 dark:text-teal-200 text-xs flex items-start gap-3 backdrop-blur-sm">
        <Info className="w-5 h-5 text-teal-600 dark:text-teal-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold block text-[var(--text-primary)]">
            Biomedical Literature & Scientific Scope
          </span>
          <p className="leading-relaxed text-[var(--text-secondary)]">
            The Biomedical AI Assistant is geared for molecular biology, genomics, and biochemical pathway research. Responses are cross-referenced against scientific literature representations and evaluated for mechanistic claim consistency.
          </p>
        </div>
      </div>
    </div>
  );
};
