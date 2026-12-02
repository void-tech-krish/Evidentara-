import React from 'react';
import { Stethoscope, Dna, Layers } from 'lucide-react';
import { DomainType } from '../../types/chat';

interface DomainSelectorProps {
  activeDomain: DomainType;
  onChange: (domain: DomainType) => void;
  disabled?: boolean;
}

export const DomainSelector: React.FC<DomainSelectorProps> = ({
  activeDomain,
  onChange,
  disabled = false,
}) => {
  const options: Array<{ id: DomainType; label: string; desc: string; icon: React.ElementType }> = [
    {
      id: 'medical',
      label: 'Medical AI',
      desc: 'Clinical concepts, symptoms, diagnosis principles',
      icon: Stethoscope,
    },
    {
      id: 'biomedical',
      label: 'Biomedical AI',
      desc: 'Molecular biology, genetics, signaling pathways',
      icon: Dna,
    },
    {
      id: 'mixed',
      label: 'Mixed Domain',
      desc: 'Cross-cutting clinical-molecular inquiries',
      icon: Layers,
    },
  ];

  return (
    <div className="flex flex-col sm:flex-row gap-2.5 p-1 bg-slate-100/80 rounded-xl border border-slate-200">
      {options.map((opt) => {
        const Icon = opt.icon;
        const isSelected = activeDomain === opt.id;

        const colorClasses = {
          medical: isSelected ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-700 hover:bg-slate-200/70',
          biomedical: isSelected ? 'bg-emerald-600 text-white shadow-sm' : 'text-slate-700 hover:bg-slate-200/70',
          mixed: isSelected ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-700 hover:bg-slate-200/70',
        };

        return (
          <button
            key={opt.id}
            type="button"
            disabled={disabled}
            onClick={() => onChange(opt.id)}
            className={`flex-1 flex items-center gap-2.5 px-3.5 py-2 rounded-lg text-left transition-all ${
              colorClasses[opt.id]
            } disabled:opacity-50 disabled:cursor-not-allowed`}
          >
            <Icon className={`w-4 h-4 shrink-0 ${isSelected ? 'text-white' : 'text-slate-500'}`} />
            <div className="min-w-0">
              <div className="text-xs font-bold leading-tight truncate">{opt.label}</div>
              <div
                className={`text-[10px] leading-tight truncate ${
                  isSelected ? 'text-white/80' : 'text-slate-500'
                }`}
              >
                {opt.desc}
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );
};
