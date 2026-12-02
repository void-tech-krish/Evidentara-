import React, { ReactNode, useState } from 'react';
import { Sidebar } from './Sidebar';
import { Header } from './Header';
import { AlertTriangle } from 'lucide-react';

interface MainLayoutProps {
  children: ReactNode;
}

export const MainLayout: React.FC<MainLayoutProps> = ({ children }) => {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Left Navigation Sidebar */}
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 lg:pl-0">
        <Header onMenuClick={() => setSidebarOpen(true)} />

        {/* Global Safety Alert Banner */}
        <div className="bg-amber-50 dark:bg-amber-950/40 border-b border-amber-200/80 dark:border-amber-500/20 px-6 py-2.5 text-xs text-amber-900 dark:text-amber-300 flex items-center gap-2 shrink-0">
          <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0" />
          <p className="leading-snug">
            <strong>Academic Research Safety Notice:</strong> This is an experimental academic research
            prototype. It is not intended for individual diagnosis, prescriptions, or clinical treatment
            decisions. Responses in Phase 1 are generated directly by the shared local LLM without external
            retrieval and are{' '}
            <span className="font-semibold underline">not evidence-verified</span>.
          </p>
        </div>

        {/* Dynamic Route Content */}
        <main className="flex-1 p-6 overflow-y-auto">{children}</main>

        {/* Academic Footer */}
        <footer className="border-t border-[var(--border-subtle)] px-6 py-3 bg-[var(--bg-surface)] text-center text-xs text-[var(--text-muted)] shrink-0">
          <p>
            Evidentara © {new Date().getFullYear()} – A Domain-Routed Retrieval-Augmented Generation
            Framework with Domain-Specific Evidence Verification.
          </p>
        </footer>
      </div>
    </div>
  );
};
