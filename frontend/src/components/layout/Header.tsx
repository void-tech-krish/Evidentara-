import React from 'react';
import { ShieldAlert, RefreshCw, Cpu, Menu, Sun, Moon } from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { useSystemStatus } from '../../hooks/useSystemStatus';
import { useTheme } from '../../context/ThemeContext';

interface HeaderProps {
  onMenuClick: () => void;
}

const PAGE_META: Record<string, { title: string; description: string }> = {
  '/': { title: 'Dashboard', description: 'Research platform overview' },
  '/chat': { title: 'AI Chat', description: 'Interactive LLM assistant' },
  '/evidence': { title: 'Evidence Explorer', description: 'Search evidence corpus' },
  '/medical': { title: 'Medical AI', description: 'Clinical domain Q&A with verification' },
  '/biomedical': { title: 'Biomedical AI', description: 'Molecular & genomic research' },
  '/analytics': { title: 'Research Analytics', description: 'Pipeline performance metrics' },
  '/status': { title: 'System Status', description: 'Backend health diagnostics' },
};

export const Header: React.FC<HeaderProps> = ({ onMenuClick }) => {
  const { systemStatus, isLoadingStatus, refreshStatus, isGenerationReady, configuredProvidersCount } =
    useSystemStatus();
  const { isDark, toggleTheme } = useTheme();
  const { pathname } = useLocation();

  const meta = PAGE_META[pathname] ?? { title: 'Evidentara', description: '' };

  return (
    <header className="h-14 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] px-4 flex items-center justify-between shrink-0 backdrop-blur-sm">
      {/* Left: Mobile hamburger + breadcrumb */}
      <div className="flex items-center gap-3">
        {/* Hamburger (mobile only) */}
        <button
          onClick={onMenuClick}
          className="lg:hidden p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)] transition-colors"
          aria-label="Open navigation"
        >
          <Menu className="w-5 h-5" />
        </button>

        {/* Page breadcrumb */}
        <div className="flex items-center gap-2.5">
          <div className="flex flex-col">
            <span className="text-sm font-semibold text-[var(--text-primary)] leading-tight">
              {meta.title}
            </span>
            {meta.description && (
              <span className="text-[11px] text-[var(--text-muted)] hidden sm:block leading-tight">
                {meta.description}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Right: Controls */}
      <div className="flex items-center gap-2 text-xs">
        {/* Phase badge */}
        <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-cyan-500/10 dark:bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-400/25">
          {systemStatus?.dataset_statistics?.current_phase ?? 'Phase 5 Active'}
        </span>

        {/* Model badge */}
        <div className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[var(--bg-surface-muted)] text-[var(--text-secondary)] border border-[var(--border-subtle)] font-mono text-[11px]">
          <Cpu className="w-3 h-3 text-[var(--accent-cyan)]" />
          <span>{systemStatus?.configured_model || 'External LLM'}</span>
        </div>

        {/* External LLM Pool indicator */}
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${
            isGenerationReady
              ? 'bg-emerald-500/10 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-400/25'
              : 'bg-amber-500/10 dark:bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-400/25'
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              isGenerationReady ? 'bg-emerald-500 animate-pulse' : 'bg-amber-500'
            }`}
          />
          <span className="hidden sm:inline">
            {isGenerationReady ? `LLM APIs (${configuredProvidersCount}/7)` : 'No API Configured'}
          </span>
        </div>

        {/* Refresh */}
        <button
          onClick={() => refreshStatus()}
          disabled={isLoadingStatus}
          className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)] transition-colors focus:outline-none"
          title="Refresh System Status"
        >
          <RefreshCw className={`w-4 h-4 ${isLoadingStatus ? 'animate-spin text-[var(--accent-cyan)]' : ''}`} />
        </button>

        {/* Research prototype badge */}
        <div
          className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 rounded-lg border border-amber-200/80 dark:border-amber-500/25 font-medium text-[11px]"
          title="Experimental academic prototype"
        >
          <ShieldAlert className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400" />
          <span>Research Prototype</span>
        </div>

        {/* Theme toggle */}
        <button
          onClick={toggleTheme}
          className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)] transition-colors focus:outline-none"
          title={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          aria-label="Toggle theme"
        >
          {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
};
