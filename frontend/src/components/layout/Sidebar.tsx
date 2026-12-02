import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  MessageSquareText,
  Compass,
  Stethoscope,
  Dna,
  BarChart3,
  Server,
  Sparkles,
  X,
  Wifi,
  WifiOff,
  Cpu,
} from 'lucide-react';
import { useSystemStatus } from '../../hooks/useSystemStatus';

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
}

const navItems = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, description: 'Overview & metrics' },
  { to: '/chat', label: 'AI Chat', icon: MessageSquareText, description: 'Interactive LLM assistant' },
  { to: '/evidence', label: 'Evidence Explorer', icon: Compass, description: 'Search evidence corpus' },
  { to: '/medical', label: 'Medical AI', icon: Stethoscope, description: 'Clinical knowledge base' },
  { to: '/biomedical', label: 'Biomedical AI', icon: Dna, description: 'Molecular & genomic research' },
  { to: '/analytics', label: 'Research Analytics', icon: BarChart3, description: 'Pipeline performance' },
  { to: '/status', label: 'System Status', icon: Server, description: 'Health diagnostics' },
];

export const Sidebar: React.FC<SidebarProps> = ({ isOpen, onClose }) => {
  const { isBackendHealthy, isGenerationReady, configuredProvidersCount, systemStatus } = useSystemStatus();

  return (
    <>
      {/* Mobile overlay */}
      {isOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`
          fixed inset-y-0 left-0 z-30 flex flex-col w-64 shrink-0
          bg-[var(--bg-sidebar)] border-r border-[var(--border-subtle)]
          transition-transform duration-300 ease-in-out
          lg:static lg:translate-x-0
          ${isOpen ? 'translate-x-0' : '-translate-x-full'}
        `}
      >
        {/* Brand Header */}
        <div className="p-5 border-b border-[var(--border-subtle)] flex items-center justify-between">
          <div className="flex items-center gap-3">
            {/* Logo mark */}
            <div className="relative w-9 h-9 rounded-xl flex items-center justify-center shrink-0">
              <div className="absolute inset-0 rounded-xl bg-gradient-to-br from-cyan-500 via-blue-600 to-violet-600 opacity-90" />
              <div className="absolute inset-0 rounded-xl bg-gradient-to-br from-cyan-400 to-violet-500 blur-sm opacity-40" />
              <Sparkles className="relative w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-[var(--text-primary)] tracking-tight leading-tight">
                Evidentara
              </h1>
              <p className="text-[10px] text-[var(--accent-cyan)] font-semibold tracking-wider uppercase">
                Biomedical AI Platform
              </p>
            </div>
          </div>
          {/* Mobile close */}
          <button
            onClick={onClose}
            className="lg:hidden p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)] transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 p-3 overflow-y-auto space-y-0.5">
          <div className="px-3 pt-1 pb-2 text-[10px] font-bold uppercase tracking-widest text-[var(--text-muted)]">
            Navigation
          </div>
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={onClose}
                className={({ isActive }) =>
                  `group relative flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 ${
                    isActive
                      ? 'bg-gradient-to-r from-cyan-500/15 to-violet-500/10 text-[var(--accent-cyan)] border border-[var(--border-accent)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)] border border-transparent'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && (
                      <span className="absolute left-0 top-1/2 -translate-y-1/2 w-0.5 h-5 rounded-r-full bg-[var(--accent-cyan)]" />
                    )}
                    <Icon
                      className={`w-4 h-4 shrink-0 transition-colors ${
                        isActive ? 'text-[var(--accent-cyan)]' : 'text-[var(--text-muted)] group-hover:text-[var(--accent-cyan)]'
                      }`}
                    />
                    <span className="truncate">{item.label}</span>
                  </>
                )}
              </NavLink>
            );
          })}
        </nav>

        {/* System Status Widget */}
        <div className="p-4 border-t border-[var(--border-subtle)]">
          <div className="rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] p-3 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-[var(--text-muted)]">
                <Server className="w-3 h-3" />
                <span>FastAPI</span>
              </div>
              <span
                className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-bold ${
                  isBackendHealthy
                    ? 'bg-emerald-500/15 text-emerald-400 dark:text-emerald-400'
                    : 'bg-rose-500/15 text-rose-400'
                }`}
              >
                <span className={`w-1.5 h-1.5 rounded-full ${isBackendHealthy ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`} />
                {isBackendHealthy ? 'ONLINE' : 'OFFLINE'}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-[var(--text-muted)]">
                {isGenerationReady ? (
                  <Wifi className="w-3 h-3" />
                ) : (
                  <WifiOff className="w-3 h-3" />
                )}
                <span>LLM APIs</span>
              </div>
              <span
                className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-bold ${
                  isGenerationReady
                    ? 'bg-emerald-500/15 text-emerald-400'
                    : 'bg-amber-500/15 text-amber-400'
                }`}
              >
                <span className={`w-1.5 h-1.5 rounded-full ${isGenerationReady ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
                {isGenerationReady ? `${configuredProvidersCount}/7 READY` : 'UNCONFIGURED'}
              </span>
            </div>

            <div className="flex items-center justify-between pt-1.5 border-t border-[var(--border-subtle)]">
              <div className="flex items-center gap-1.5 text-[var(--text-muted)]">
                <Cpu className="w-3 h-3" />
                <span>Model</span>
              </div>
              <span className="font-mono text-[10px] text-[var(--text-secondary)] truncate max-w-[100px]">
                {systemStatus?.configured_model || 'External LLM'}
              </span>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
};
