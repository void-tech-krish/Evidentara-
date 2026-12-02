import React, { ReactNode } from 'react';

interface StatusCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: ReactNode;
  badge?: {
    text: string;
    variant: 'success' | 'warning' | 'danger' | 'info';
  };
  className?: string;
}

export const StatusCard: React.FC<StatusCardProps> = ({
  title,
  value,
  subtitle,
  icon,
  badge,
  className = '',
}) => {
  const badgeStyles = {
    success: 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-400 border-emerald-400/25',
    warning: 'bg-amber-500/10 text-amber-700 dark:text-amber-400 border-amber-400/25',
    danger: 'bg-rose-500/10 text-rose-700 dark:text-rose-400 border-rose-400/25',
    info: 'bg-cyan-500/10 text-cyan-700 dark:text-cyan-400 border-cyan-400/25',
  };

  return (
    <div
      className={`rounded-2xl sci-card p-5 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg ${className}`}
    >
      <div className="flex items-center justify-between mb-3">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
          {title}
        </span>
        <div className="p-2 rounded-xl bg-[var(--bg-surface-muted)] text-[var(--text-primary)] border border-[var(--border-subtle)]">
          {icon}
        </div>
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <div className="text-2xl font-bold text-[var(--text-primary)] tracking-tight">
          {value}
        </div>
        {badge && (
          <span
            className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${badgeStyles[badge.variant]}`}
          >
            {badge.text}
          </span>
        )}
      </div>
      {subtitle && (
        <p className="mt-2 text-xs text-[var(--text-muted)] leading-relaxed">{subtitle}</p>
      )}
    </div>
  );
};
