import React from 'react';
import {
  Activity,
  HeartPulse,
  Thermometer,
  Wind,
  Stethoscope,
  Info,
  CheckCircle2,
} from 'lucide-react';

interface VitalSign {
  name: string;
  normalRange: string;
  unit: string;
  significance: string;
  icon: React.ElementType;
  accent: string;
}

const NORMAL_VITALS: VitalSign[] = [
  {
    name: 'Blood Pressure',
    normalRange: '< 120 / 80',
    unit: 'mmHg',
    significance: 'Measures systolic & diastolic arterial resistance',
    icon: HeartPulse,
    accent: 'text-rose-500',
  },
  {
    name: 'Resting Heart Rate',
    normalRange: '60 – 100',
    unit: 'BPM',
    significance: 'Basal cardiac beats per minute at rest',
    icon: Activity,
    accent: 'text-pink-500',
  },
  {
    name: 'Blood Oxygen (SpO₂)',
    normalRange: '95 – 100',
    unit: '%',
    significance: 'Percentage of oxygenated hemoglobin in arteries',
    icon: Wind,
    accent: 'text-cyan-500',
  },
  {
    name: 'Body Temperature',
    normalRange: '36.5 – 37.5',
    unit: '°C (97.7–99.5°F)',
    significance: 'Core thermal homeostasis maintained by hypothalamus',
    icon: Thermometer,
    accent: 'text-amber-500',
  },
];

const MEDICAL_TOPICS = [
  {
    title: 'Cardiovascular Vitality',
    subtitle: 'Heart, Arteries & Microcirculation',
    points: [
      'The heart pumps ~7,500 liters of blood daily through 60,000 miles of vessels.',
      'Regular aerobic exercise lowers resting arterial resistance and prevents atherosclerosis.',
      'Dietary sodium reduction helps maintain elastic vascular endothelial health.',
    ],
  },
  {
    title: 'Metabolic & Blood Sugar Regulation',
    subtitle: 'Pancreas, Liver & Glucose Homeostasis',
    points: [
      'Insulin facilitates cellular absorption of glucose for ATP energy synthesis.',
      'Dietary fiber slows carbohydrate breakdown, preventing sharp blood sugar spikes.',
      'Hydration supports renal clearance and prevents excessive ketone accumulation.',
    ],
  },
  {
    title: 'Immune Resilience & Lymphatics',
    subtitle: 'White Blood Cells, Antibodies & Spleen',
    points: [
      'Innate immunity provides rapid broad defense; adaptive immunity creates targeted antibodies.',
      'Over 70% of the active immune tissue resides within the gastrointestinal gut microbiome.',
      'Adequate sleep triggers release of protective cytokines that combat pathogens.',
    ],
  },
];

export const MedicalBasics: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Section Header */}
      <div>
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-blue-500/10 dark:bg-blue-500/15 text-blue-600 dark:text-blue-400 border border-blue-400/30 mb-2">
          <Stethoscope className="w-3.5 h-3.5 text-blue-500" />
          <span>Clinical & Physiological Essentials</span>
        </div>
        <h2 className="text-xl sm:text-2xl font-bold text-[var(--text-primary)] tracking-tight">
          Everyday Medical Knowledge & Normal Vitals
        </h2>
        <p className="text-xs sm:text-sm text-[var(--text-secondary)] mt-1">
          Fundamental biological benchmarks and understanding of key organ systems for proactive self-care.
        </p>
      </div>

      {/* Normal Vitals Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {NORMAL_VITALS.map((vital) => {
          const Icon = vital.icon;
          return (
            <div
              key={vital.name}
              className="rounded-2xl sci-card p-5 border border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:-translate-y-1 transition-all duration-200"
            >
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider">
                  {vital.name}
                </span>
                <div className="p-2 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)]">
                  <Icon className={`w-4 h-4 ${vital.accent}`} />
                </div>
              </div>
              <div className="flex items-baseline gap-1.5">
                <span className="text-2xl font-black text-[var(--text-primary)] tracking-tight">
                  {vital.normalRange}
                </span>
                <span className="text-xs font-semibold text-[var(--text-muted)]">
                  {vital.unit}
                </span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)] mt-2 leading-relaxed">
                {vital.significance}
              </p>
            </div>
          );
        })}
      </div>

      {/* Medical Knowledge Foundations */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {MEDICAL_TOPICS.map((topic, i) => (
          <div
            key={i}
            className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col justify-between"
          >
            <div>
              <div className="mb-3">
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  {topic.title}
                </h3>
                <span className="text-xs text-[var(--text-muted)] font-medium">
                  {topic.subtitle}
                </span>
              </div>
              <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
                {topic.points.map((pt, pIdx) => (
                  <div key={pIdx} className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                    <CheckCircle2 className="w-3.5 h-3.5 text-cyan-500 mt-0.5 shrink-0" />
                    <span className="leading-relaxed">{pt}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* When to Seek Care Notice */}
      <div className="p-4 rounded-2xl bg-cyan-500/10 border border-cyan-400/25 flex items-start gap-3 text-xs text-cyan-950 dark:text-cyan-200">
        <Info className="w-5 h-5 text-cyan-600 dark:text-cyan-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold block text-[var(--text-primary)]">
            Preventative Health & Triage Note
          </span>
          <p className="leading-relaxed text-[var(--text-secondary)]">
            Healthy habits and general medical knowledge empower personal awareness, but never replace clinical diagnosis or professional care. If experiencing acute chest pressure, sudden numbness, shortness of breath, or severe allergic symptoms, always seek immediate emergency medical care.
          </p>
        </div>
      </div>
    </div>
  );
};
