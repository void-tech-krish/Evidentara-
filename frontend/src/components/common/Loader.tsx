import React from 'react';
import { Loader2 } from 'lucide-react';

interface LoaderProps {
  label?: string;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

export const Loader: React.FC<LoaderProps> = ({ label = 'Loading...', size = 'md', className = '' }) => {
  const iconSizes = {
    sm: 'w-4 h-4',
    md: 'w-6 h-6',
    lg: 'w-8 h-8',
  };

  return (
    <div className={`flex flex-col items-center justify-center p-4 text-[var(--text-muted)] ${className}`}>
      <Loader2 className={`${iconSizes[size]} animate-spin text-[var(--accent-cyan)] mb-2`} />
      {label && <p className="text-xs font-medium text-[var(--text-muted)] tracking-wide">{label}</p>}
    </div>
  );
};
