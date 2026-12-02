import React from 'react';
import { Stethoscope, Dna, ArrowRight, Database, FileCheck, ShieldCheck } from 'lucide-react';
import { Link } from 'react-router-dom';

interface DomainCardProps {
  domain: 'medical' | 'biomedical';
  title: string;
  subtitle: string;
  description: string;
  promptMode: string;
  knowledgeSources: string[];
  documentCount?: string | number;
  qaCount?: string | number;
  coverageNote?: string;
  linkTo: string;
}

export const DomainCard: React.FC<DomainCardProps> = ({
  domain,
  title,
  subtitle,
  description,
  promptMode,
  knowledgeSources,
  documentCount,
  qaCount,
  coverageNote,
  linkTo,
}) => {
  const isMedical = domain === 'medical';

  return (
    <div
      className={`rounded-2xl sci-card p-6 flex flex-col justify-between transition-all duration-300 hover:shadow-xl hover:-translate-y-1 relative overflow-hidden group ${
        isMedical
          ? 'hover:border-blue-500/40'
          : 'hover:border-teal-500/40'
      }`}
    >
      {/* Ambient gradient glow on hover */}
      <div
        className={`absolute -right-20 -top-20 w-48 h-48 rounded-full blur-3xl opacity-20 pointer-events-none transition-opacity duration-300 group-hover:opacity-40 ${
          isMedical ? 'bg-blue-500' : 'bg-teal-500'
        }`}
      />

      <div>
        {/* Domain Icon & Title */}
        <div className="flex items-center gap-3 mb-4">
          <div
            className={`w-11 h-11 rounded-xl flex items-center justify-center text-white shadow-md relative overflow-hidden ${
              isMedical
                ? 'bg-gradient-to-br from-blue-600 to-indigo-700 shadow-blue-500/20'
                : 'bg-gradient-to-br from-teal-500 to-emerald-700 shadow-teal-500/20'
            }`}
          >
            {isMedical ? <Stethoscope className="w-5 h-5 relative z-10" /> : <Dna className="w-5 h-5 relative z-10" />}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-lg font-bold text-[var(--text-primary)] tracking-tight">{title}</h3>
              <span
                className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                  isMedical
                    ? 'bg-blue-500/10 text-blue-600 dark:text-blue-400 border-blue-400/30'
                    : 'bg-teal-500/10 text-teal-600 dark:text-teal-400 border-teal-400/30'
                }`}
              >
                {isMedical ? 'ModernBERT-MedNLI' : 'BioNLI-BiomedBERT'}
              </span>
            </div>
            <p className="text-xs text-[var(--text-muted)] font-medium">{subtitle}</p>
          </div>
        </div>

        <p className="text-sm text-[var(--text-secondary)] leading-relaxed mb-4">{description}</p>

        {/* Dynamic Corpus Metrics */}
        {(documentCount !== undefined || qaCount !== undefined) && (
          <div className="grid grid-cols-2 gap-2 mb-4 p-3 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] text-xs">
            <div className="flex items-center gap-2">
              <Database className={`w-4 h-4 ${isMedical ? 'text-blue-500' : 'text-teal-500'}`} />
              <div>
                <span className="text-[10px] uppercase font-bold text-[var(--text-muted)] block">
                  Valid Documents
                </span>
                <span className="font-bold text-[var(--text-primary)]">
                  {typeof documentCount === 'number' ? documentCount.toLocaleString() : documentCount}
                </span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <FileCheck className={`w-4 h-4 ${isMedical ? 'text-blue-500' : 'text-teal-500'}`} />
              <div>
                <span className="text-[10px] uppercase font-bold text-[var(--text-muted)] block">
                  QA Pairs
                </span>
                <span className="font-bold text-[var(--text-primary)]">
                  {typeof qaCount === 'number' ? qaCount.toLocaleString() : qaCount}
                </span>
              </div>
            </div>
          </div>
        )}

        {coverageNote && (
          <div
            className={`text-xs p-2.5 rounded-xl mb-4 border ${
              isMedical
                ? 'bg-blue-500/10 text-blue-800 dark:text-blue-300 border-blue-400/25'
                : 'bg-amber-500/10 text-amber-800 dark:text-amber-300 border-amber-400/25'
            }`}
          >
            {coverageNote}
          </div>
        )}

        {/* Operational Guidelines & Sources */}
        <div className="space-y-2.5 text-xs border-t border-[var(--border-subtle)] pt-3.5">
          <div>
            <span className="font-semibold text-[var(--text-primary)]">Prompt Grounding:</span>
            <span className="ml-1.5 text-[var(--text-secondary)]">{promptMode}</span>
          </div>
          <div>
            <span className="font-semibold text-[var(--text-primary)]">Knowledge Sources:</span>
            <ul className="list-disc list-inside mt-1 space-y-0.5 text-[var(--text-muted)]">
              {knowledgeSources.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      <div className="mt-6 pt-4 border-t border-[var(--border-subtle)] flex items-center justify-between">
        <span
          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${
            isMedical
              ? 'bg-blue-500/10 text-blue-700 dark:text-blue-300 border-blue-400/20'
              : 'bg-teal-500/10 text-teal-700 dark:text-teal-300 border-teal-400/20'
          }`}
        >
          <ShieldCheck className="w-3.5 h-3.5" />
          <span>Active Dual Engine</span>
        </span>
        <Link
          to={linkTo}
          className={`inline-flex items-center gap-1.5 text-xs font-semibold transition-colors ${
            isMedical
              ? 'text-blue-600 dark:text-blue-400 hover:text-blue-700 dark:hover:text-blue-300'
              : 'text-teal-600 dark:text-teal-400 hover:text-teal-700 dark:hover:text-teal-300'
          }`}
        >
          <span>Explore Pipeline</span>
          <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
        </Link>
      </div>
    </div>
  );
};
