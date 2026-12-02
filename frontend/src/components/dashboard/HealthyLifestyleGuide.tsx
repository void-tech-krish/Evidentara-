import React from 'react';
import {
  Heart,
  Droplets,
  Moon,
  Apple,
  Dumbbell,
  Brain,
  ShieldCheck,
  Sparkles,
  CheckCircle2,
  Sun,
  Flame,
} from 'lucide-react';

interface HealthPillar {
  title: string;
  category: string;
  description: string;
  recommendation: string;
  icon: React.ElementType;
  gradient: string;
  accentColor: string;
  tips: string[];
}

const HEALTH_PILLARS: HealthPillar[] = [
  {
    title: 'Nutritious & Balanced Diet',
    category: 'Metabolic & Cellular Health',
    description:
      'Fuel your body with unprocessed, whole foods rich in antioxidants, complex carbohydrates, dietary fiber, and healthy fats.',
    recommendation: 'Half your plate with colorful vegetables & fruits daily',
    icon: Apple,
    gradient: 'from-emerald-500/15 via-teal-500/10 to-transparent border-emerald-400/30',
    accentColor: 'text-emerald-500',
    tips: [
      'Prioritize leafy greens, berries, legumes, and nuts',
      'Minimize refined sugars, trans-fats, and high-sodium snacks',
      'Incorporate omega-3 fatty acids for cardiovascular defense',
    ],
  },
  {
    title: 'Physical Activity & Strength',
    category: 'Cardiovascular & Musculoskeletal',
    description:
      'Consistent physical exercise elevates cardiovascular fitness, enhances insulin sensitivity, and promotes bone density.',
    recommendation: 'At least 150 mins moderate cardio + 2 strength days/week',
    icon: Dumbbell,
    gradient: 'from-blue-500/15 via-indigo-500/10 to-transparent border-blue-400/30',
    accentColor: 'text-blue-500',
    tips: [
      'Aim for 8,000–10,000 daily steps with brisk walking',
      'Incorporate resistance training to preserve lean muscle mass',
      'Take 5-minute stretch breaks every hour of desk work',
    ],
  },
  {
    title: 'Restorative Sleep & Recovery',
    category: 'Neurological & Hormonal Repair',
    description:
      'Quality sleep is when the brain clears metabolic waste through the glymphatic system and cells undergo crucial regenerative repair.',
    recommendation: '7 to 9 hours of uninterrupted sleep each night',
    icon: Moon,
    gradient: 'from-indigo-500/15 via-purple-500/10 to-transparent border-indigo-400/30',
    accentColor: 'text-indigo-400',
    tips: [
      'Maintain consistent sleep & wake times even on weekends',
      'Avoid blue light screens at least 45 minutes before bedtime',
      'Keep your sleeping environment cool, quiet, and dark',
    ],
  },
  {
    title: 'Cellular Hydration',
    category: 'Renal & Circulation Support',
    description:
      'Water constitutes over 60% of the human body, facilitating nutrient transport, temperature regulation, and joint lubrication.',
    recommendation: '2.5 to 3.5 Liters of water daily depending on activity',
    icon: Droplets,
    gradient: 'from-cyan-500/15 via-sky-500/10 to-transparent border-cyan-400/30',
    accentColor: 'text-cyan-500',
    tips: [
      'Start your morning with a large glass of pure water',
      'Replenish electrolytes after intensive exercise or heat',
      'Limit dehydrating beverages high in caffeine and alcohol',
    ],
  },
  {
    title: 'Mental Wellbeing & Stress Care',
    category: 'Neuroendocrine Balance',
    description:
      'Chronic psychological stress elevates cortisol and systemic inflammation. Mindful habits nurture neural resilience and emotional harmony.',
    recommendation: '10–15 minutes of mindfulness or breathwork daily',
    icon: Brain,
    gradient: 'from-violet-500/15 via-fuchsia-500/10 to-transparent border-violet-400/30',
    accentColor: 'text-violet-400',
    tips: [
      'Practice 4-7-8 diaphragmatic breathing during tense moments',
      'Spend time in nature to naturally lower heart rate and cortisol',
      'Foster meaningful social connections and daily gratitude',
    ],
  },
  {
    title: 'Preventive Screenings & Care',
    category: 'Clinical Health Defense',
    description:
      'Early detection through routine medical check-ups and biomarker monitoring is the single most effective tool for long-term health.',
    recommendation: 'Annual comprehensive wellness exam & routine labs',
    icon: ShieldCheck,
    gradient: 'from-rose-500/15 via-amber-500/10 to-transparent border-rose-400/30',
    accentColor: 'text-rose-500',
    tips: [
      'Check blood pressure regularly (target < 120/80 mmHg)',
      'Monitor lipid profile, fasting glucose / HbA1c, and Vitamin D',
      'Keep vaccinations up-to-date and maintain dental checkups',
    ],
  },
];

const DAILY_HABITS = [
  { icon: Sun, label: 'Morning Sunlight', detail: '10–15 mins morning natural light sets your circadian rhythm', time: 'Morning' },
  { icon: Droplets, label: 'Hydration Kickstart', detail: '500ml water upon waking to rehydrate internal organs', time: 'Morning' },
  { icon: Flame, label: 'Active Movement', detail: 'Brisk walk, stairs, or workout to activate cardiovascular system', time: 'Midday' },
  { icon: Apple, label: 'Antioxidant Intake', detail: 'Incorporate vibrant fruits, greens, and lean protein', time: 'Meals' },
  { icon: Moon, label: 'Digital Sunset', detail: 'Dim bright screens 1 hour before sleep for melatonin release', time: 'Evening' },
];

export const HealthyLifestyleGuide: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Section Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 dark:bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border border-emerald-400/30 mb-2">
            <Heart className="w-3.5 h-3.5 text-emerald-500 fill-emerald-500/20" />
            <span>Preventive Wellness Guide</span>
          </div>
          <h2 className="text-xl sm:text-2xl font-bold text-[var(--text-primary)] tracking-tight">
            Foundations of a Healthy Life
          </h2>
          <p className="text-xs sm:text-sm text-[var(--text-secondary)] mt-1">
            Evidence-backed medical lifestyle principles designed to bolster immune resilience, cardiovascular vitality, and longevity.
          </p>
        </div>
      </div>

      {/* 6 Key Pillars Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
        {HEALTH_PILLARS.map((pillar) => {
          const Icon = pillar.icon;
          return (
            <div
              key={pillar.title}
              className={`rounded-2xl sci-card p-6 flex flex-col justify-between transition-all duration-300 hover:shadow-xl hover:-translate-y-1 relative overflow-hidden group border bg-gradient-to-br ${pillar.gradient}`}
            >
              <div>
                <div className="flex items-center justify-between mb-4">
                  <div className="p-3 rounded-xl bg-[var(--bg-surface)] shadow-md border border-[var(--border-subtle)]">
                    <Icon className={`w-5 h-5 ${pillar.accentColor}`} />
                  </div>
                  <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded-full bg-[var(--bg-surface)] text-[var(--text-muted)] border border-[var(--border-subtle)]">
                    {pillar.category}
                  </span>
                </div>

                <h3 className="text-base font-bold text-[var(--text-primary)] mb-1 group-hover:text-cyan-500 transition-colors">
                  {pillar.title}
                </h3>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
                  {pillar.description}
                </p>

                {/* Recommendation pill */}
                <div className="p-2.5 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] mb-4">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)] block mb-0.5">
                    Target Goal
                  </span>
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    {pillar.recommendation}
                  </span>
                </div>

                {/* Practical tips */}
                <div className="space-y-1.5 pt-2 border-t border-[var(--border-subtle)]">
                  {pillar.tips.map((tip, i) => (
                    <div key={i} className="flex items-start gap-2 text-xs text-[var(--text-muted)]">
                      <CheckCircle2 className={`w-3.5 h-3.5 mt-0.5 shrink-0 ${pillar.accentColor}`} />
                      <span className="leading-tight">{tip}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Daily Wellness Habits Checklist Strip */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="flex items-center gap-2 mb-4">
          <Sparkles className="w-4 h-4 text-cyan-500" />
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Daily Habits for Optimal Wellbeing
          </h3>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {DAILY_HABITS.map((habit, idx) => {
            const Icon = habit.icon;
            return (
              <div
                key={idx}
                className="p-3.5 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] flex flex-col justify-between hover:border-[var(--border-accent)] transition-colors"
              >
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded bg-[var(--bg-surface)] text-[var(--accent-cyan)] border border-[var(--border-subtle)]">
                      {habit.time}
                    </span>
                    <Icon className="w-4 h-4 text-[var(--accent-cyan)]" />
                  </div>
                  <h4 className="text-xs font-bold text-[var(--text-primary)] mb-1">
                    {habit.label}
                  </h4>
                  <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                    {habit.detail}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
