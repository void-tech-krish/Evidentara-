import React from 'react';
import { HeartAnatomy } from '../illustrations/HeartAnatomy';
import { BrainWellness } from '../illustrations/BrainWellness';
import { LungsRespiratory } from '../illustrations/LungsRespiratory';
import {
  Heart,
  Brain,
  Wind,
  CheckCircle2,
} from 'lucide-react';

export const OrganSystemsGallery: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-rose-500/10 dark:bg-rose-500/15 text-rose-600 dark:text-rose-400 border border-rose-400/30 mb-2">
            <Heart className="w-3.5 h-3.5 text-rose-500 fill-rose-500/20" />
            <span>Vital Organ Anatomy & Physiology</span>
          </div>
          <h2 className="text-xl sm:text-2xl font-bold text-[var(--text-primary)] tracking-tight">
            Human Physiology & Vital Systems
          </h2>
          <p className="text-xs sm:text-sm text-[var(--text-secondary)] mt-1">
            Visual breakdown of the central organs maintaining cardiovascular circulation, neural cognition, and respiratory gas exchange.
          </p>
        </div>
      </div>

      {/* 3 Organ Visual Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Cardiovascular Card */}
        <div className="rounded-3xl sci-card p-6 border border-[var(--border-subtle)] bg-gradient-to-b from-rose-500/10 via-[var(--bg-surface)] to-[var(--bg-surface)] flex flex-col justify-between hover:shadow-xl transition-all duration-300 hover:-translate-y-1 relative overflow-hidden group">
          <div className="absolute top-0 right-0 w-36 h-36 bg-rose-500/10 rounded-full blur-2xl pointer-events-none" />

          <div>
            {/* Header pill */}
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <div className="p-2 rounded-xl bg-rose-500/15 text-rose-500 border border-rose-400/25">
                  <Heart className="w-4 h-4 fill-rose-500/20" />
                </div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Cardiovascular System
                </h3>
              </div>
              <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-rose-500/10 text-rose-600 dark:text-rose-400 border border-rose-400/20">
                Heart & Arteries
              </span>
            </div>

            <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
              Pumps ~7,500 liters of blood daily, generating rhythmic pressure gradients that supply oxygen and glucose to every cell.
            </p>

            {/* Illustration */}
            <div className="flex justify-center items-center py-2 my-2 bg-[var(--bg-surface-muted)] rounded-2xl border border-[var(--border-subtle)]">
              <HeartAnatomy width={190} height={190} className="drop-shadow-[0_0_15px_rgba(244,63,94,0.3)]" />
            </div>

            {/* Key Clinical Vitals & Targets */}
            <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-rose-500 mt-0.5 shrink-0" />
                <span><strong>Target Blood Pressure:</strong> &lt; 120/80 mmHg</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-rose-500 mt-0.5 shrink-0" />
                <span><strong>Resting Pulse:</strong> 60–100 beats per minute</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-rose-500 mt-0.5 shrink-0" />
                <span><strong>Arterial Health:</strong> Aerobic exercise maintains vessel elasticity</span>
              </div>
            </div>
          </div>
        </div>

        {/* Neurological & Brain Card */}
        <div className="rounded-3xl sci-card p-6 border border-[var(--border-subtle)] bg-gradient-to-b from-indigo-500/10 via-[var(--bg-surface)] to-[var(--bg-surface)] flex flex-col justify-between hover:shadow-xl transition-all duration-300 hover:-translate-y-1 relative overflow-hidden group">
          <div className="absolute top-0 right-0 w-36 h-36 bg-indigo-500/10 rounded-full blur-2xl pointer-events-none" />

          <div>
            {/* Header pill */}
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <div className="p-2 rounded-xl bg-indigo-500/15 text-indigo-500 border border-indigo-400/25">
                  <Brain className="w-4 h-4" />
                </div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Cerebral & Neural System
                </h3>
              </div>
              <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border border-indigo-400/20">
                Brain & Synapses
              </span>
            </div>

            <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
              Over 86 billion neurons communicating via electrochemical synapses to regulate memory, autonomic function, and cognition.
            </p>

            {/* Illustration */}
            <div className="flex justify-center items-center py-2 my-2 bg-[var(--bg-surface-muted)] rounded-2xl border border-[var(--border-subtle)]">
              <BrainWellness width={190} height={190} className="drop-shadow-[0_0_15px_rgba(99,102,241,0.3)]" />
            </div>

            {/* Key Clinical Vitals & Targets */}
            <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-indigo-500 mt-0.5 shrink-0" />
                <span><strong>Sleep Restoration:</strong> 7–9 hrs for glymphatic clearance</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-indigo-500 mt-0.5 shrink-0" />
                <span><strong>Neuroplasticity:</strong> Continuous learning stimulates synaptic density</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-indigo-500 mt-0.5 shrink-0" />
                <span><strong>Stress Regulation:</strong> Breathwork calms the sympathetic axis</span>
              </div>
            </div>
          </div>
        </div>

        {/* Respiratory & Pulmonary Card */}
        <div className="rounded-3xl sci-card p-6 border border-[var(--border-subtle)] bg-gradient-to-b from-sky-500/10 via-[var(--bg-surface)] to-[var(--bg-surface)] flex flex-col justify-between hover:shadow-xl transition-all duration-300 hover:-translate-y-1 relative overflow-hidden group">
          <div className="absolute top-0 right-0 w-36 h-36 bg-sky-500/10 rounded-full blur-2xl pointer-events-none" />

          <div>
            {/* Header pill */}
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <div className="p-2 rounded-xl bg-sky-500/15 text-sky-500 border border-sky-400/25">
                  <Wind className="w-4 h-4" />
                </div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Respiratory & Gas Exchange
                </h3>
              </div>
              <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-sky-500/10 text-sky-600 dark:text-sky-400 border border-sky-400/20">
                Lungs & Alveoli
              </span>
            </div>

            <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
              ~300 million alveoli with 100 m² surface area facilitating continuous oxygen uptake and carbon dioxide clearance.
            </p>

            {/* Illustration */}
            <div className="flex justify-center items-center py-2 my-2 bg-[var(--bg-surface-muted)] rounded-2xl border border-[var(--border-subtle)]">
              <LungsRespiratory width={190} height={190} className="drop-shadow-[0_0_15px_rgba(56,189,248,0.3)]" />
            </div>

            {/* Key Clinical Vitals & Targets */}
            <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-sky-500 mt-0.5 shrink-0" />
                <span><strong>Blood Oxygen:</strong> SpO₂ 95% – 100% on ambient air</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-sky-500 mt-0.5 shrink-0" />
                <span><strong>Breathing Rate:</strong> 12–20 relaxed breaths per minute</span>
              </div>
              <div className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 text-sky-500 mt-0.5 shrink-0" />
                <span><strong>Lung Capacity:</strong> Aerobic conditioning enhances tidal volume</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
