import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Stethoscope,
  Heart,
  Pill,
  AlertCircle,
  MessageSquareText,
  Send,
  FileText,
  CheckCircle2,
  ShieldCheck,
  Sparkles,
  Thermometer,
  Activity,
  ArrowRight,
  BookOpen,
} from 'lucide-react';

interface ClinicalCategory {
  title: string;
  subtitle: string;
  icon: React.ElementType;
  badge: string;
  description: string;
  keyTopics: string[];
}

const CLINICAL_CATEGORIES: ClinicalCategory[] = [
  {
    title: 'Cardiovascular & Circulatory Health',
    subtitle: 'Arterial Pressure, Heart Health & Lipids',
    icon: Heart,
    badge: 'Cardiology',
    description:
      'Understanding essential hypertension, coronary artery disease, lipid profiles, and cardiovascular risk reduction.',
    keyTopics: [
      'Hypertension thresholds (<120/80 mmHg ideal vs. Stage 1/2)',
      'Atherosclerosis and LDL/HDL cholesterol balance',
      'Heart failure warning signs: peripheral edema & dyspnea',
    ],
  },
  {
    title: 'Endocrine & Metabolic Wellness',
    subtitle: 'Blood Glucose, Insulin & Thyroid',
    icon: Activity,
    badge: 'Endocrinology',
    description:
      'Physiological mechanisms of glycemic regulation, insulin sensitivity, thyroid hormone function, and metabolic syndrome.',
    keyTopics: [
      'Type 1 vs. Type 2 diabetes pathology and HbA1c monitoring',
      'Thyroid regulation: TSH, Free T3/T4, hypo- vs. hyper-thyroidism',
      'Nutritional fiber impact on postprandial glycemic excursions',
    ],
  },
  {
    title: 'Pharmacology & Medication Safety',
    subtitle: 'Prescription Classes, Interactions & Dosing',
    icon: Pill,
    badge: 'Pharmacotherapy',
    description:
      'Safe administration principles, common drug interactions, side-effect profiles, and antibiotic stewardship.',
    keyTopics: [
      'Antihypertensives: ACE inhibitors, ARBs, Beta-blockers, CCBs',
      'Analgesic precautions: Acetaminophen hepatotoxicity vs. NSAID renal risks',
      'Drug-food interactions (e.g., grapefruit juice & CYP3A4 inhibitors)',
    ],
  },
  {
    title: 'Diagnostic Lab Tests & Vitals',
    subtitle: 'Blood Work, Biomarkers & Interpretation',
    icon: Thermometer,
    badge: 'Diagnostics',
    description:
      'Clear explanations of routine laboratory investigations, standard reference intervals, and clinical significance.',
    keyTopics: [
      'Complete Blood Count (CBC): Hemoglobin, WBC, Platelets',
      'Comprehensive Metabolic Panel (CMP): Electrolytes, BUN, Creatinine',
      'Inflammatory biomarkers: High-sensitivity CRP & ESR',
    ],
  },
];

const CLINICAL_SAMPLE_QUESTIONS = [
  {
    q: 'What are the early warning signs and clinical staging of Type 2 Diabetes?',
    category: 'Endocrinology',
  },
  {
    q: 'How do ACE inhibitors differ from ARBs in managing essential hypertension?',
    category: 'Pharmacology',
  },
  {
    q: 'What are the diagnostic criteria and symptoms for Adult Acute Lymphoblastic Leukemia?',
    category: 'Hematology',
  },
  {
    q: 'What is the standard emergency protocol for suspected acute myocardial infarction?',
    category: 'Emergency Care',
  },
  {
    q: 'How is chronic kidney disease staged based on eGFR and albuminuria levels?',
    category: 'Nephrology',
  },
  {
    q: 'What are the red-flag clinical symptoms of acute appendicitis versus gastroenteritis?',
    category: 'Gastroenterology',
  },
];

const CLINICAL_SAFETY_PRINCIPLES = [
  {
    title: 'Evidence-Grounded Insights',
    desc: 'Medical responses cite peer-reviewed clinical literature and NIH guidelines rather than speculative extrapolation.',
  },
  {
    title: 'Explicit Diagnostic Abstention',
    desc: 'The AI assists with medical education and symptom awareness, explicitly advising clinical consultation for real diagnosis.',
  },
  {
    title: 'Uncertainty Admission',
    desc: 'When clinical evidence is ambiguous or incomplete, the system transparently indicates evidentiary boundaries.',
  },
];

export const MedicalAI: React.FC = () => {
  const navigate = useNavigate();
  const [customQuery, setCustomQuery] = useState('');

  const handleLaunchChat = (query: string) => {
    if (!query.trim()) return;
    navigate('/chat', { state: { prompt: query.trim(), domain: 'medical' } });
  };

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Hero Banner */}
      <div className="rounded-3xl sci-card p-6 sm:p-8 border border-[var(--border-subtle)] bg-gradient-to-br from-blue-500/10 via-indigo-500/5 to-transparent relative overflow-hidden">
        <div className="relative z-10 flex flex-col sm:flex-row sm:items-center justify-between gap-6">
          <div className="space-y-3">
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-blue-500/15 text-blue-600 dark:text-blue-400 border border-blue-400/30">
              <Stethoscope className="w-3.5 h-3.5 text-blue-500" />
              <span>Clinical Medicine & Patient Guidance</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-black text-[var(--text-primary)] tracking-tight">
              Medical Knowledge & Clinical AI
            </h1>
            <p className="text-xs sm:text-sm text-[var(--text-secondary)] max-w-2xl leading-relaxed">
              Explore evidence-based medical information, common disease pathways, pharmaceutical guidelines, and diagnostic laboratory interpretations powered by clinical AI verification.
            </p>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-sm shrink-0 flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl bg-blue-600 flex items-center justify-center text-white shadow-md shadow-blue-500/20">
              <ShieldCheck className="w-6 h-6" />
            </div>
            <div>
              <span className="text-[11px] font-bold text-[var(--text-muted)] uppercase block">
                Safety Protocol
              </span>
              <span className="text-xs font-bold text-[var(--text-primary)]">
                Clinical Grounding Active
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Free-form Clinical Query Console */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm sm:text-base font-bold text-[var(--text-primary)] flex items-center gap-2">
            <MessageSquareText className="w-4 h-4 text-blue-500" />
            <span>Consult Medical AI (Clinical Inquiry)</span>
          </h2>
          <span className="text-[10px] font-semibold text-blue-600 dark:text-blue-400 bg-blue-500/10 px-2.5 py-0.5 rounded-full border border-blue-400/25">
            Clinical Safety Prompting
          </span>
        </div>
        <p className="text-xs text-[var(--text-secondary)]">
          Ask any clinical symptom question, medication query, or physiological concept. The assistant uses safety-grounded clinical knowledge with diagnosis abstention.
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            value={customQuery}
            onChange={(e) => setCustomQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleLaunchChat(customQuery)}
            placeholder="e.g. What are the key clinical indicators of chronic heart failure and recommended lifestyle adjustments?"
            className="flex-1 px-4 py-2.5 text-xs sm:text-sm bg-[var(--bg-surface-muted)] text-[var(--text-primary)] border border-[var(--border-subtle)] rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 placeholder-[var(--text-muted)]"
          />
          <button
            onClick={() => handleLaunchChat(customQuery)}
            disabled={!customQuery.trim()}
            className="inline-flex items-center gap-2 px-5 py-2.5 bg-blue-600 hover:bg-blue-500 text-white rounded-xl text-xs sm:text-sm font-semibold transition-all duration-200 disabled:opacity-50 shadow-md shadow-blue-500/20 shrink-0"
          >
            <span>Ask Clinical AI</span>
            <Send className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Clinical Knowledge Domains */}
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-blue-500" />
          <h2 className="text-base font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Key Clinical Medicine Domains
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {CLINICAL_CATEGORIES.map((cat) => {
            const Icon = cat.icon;
            return (
              <div
                key={cat.title}
                className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col justify-between hover:shadow-lg transition-all duration-200 hover:-translate-y-0.5"
              >
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <div className="p-2.5 rounded-xl bg-blue-500/10 text-blue-500 border border-blue-400/20">
                      <Icon className="w-5 h-5" />
                    </div>
                    <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-[var(--bg-surface-muted)] text-[var(--text-muted)] border border-[var(--border-subtle)]">
                      {cat.badge}
                    </span>
                  </div>

                  <h3 className="text-base font-bold text-[var(--text-primary)] mb-1">
                    {cat.title}
                  </h3>
                  <p className="text-xs text-[var(--text-muted)] font-medium mb-3">
                    {cat.subtitle}
                  </p>
                  <p className="text-xs text-[var(--text-secondary)] leading-relaxed mb-4">
                    {cat.description}
                  </p>

                  <div className="space-y-2 pt-3 border-t border-[var(--border-subtle)]">
                    {cat.keyTopics.map((topic, i) => (
                      <div key={i} className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                        <CheckCircle2 className="w-3.5 h-3.5 text-blue-500 mt-0.5 shrink-0" />
                        <span className="leading-snug">{topic}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Interactive Clinical Sample Questions */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-blue-500" />
            <h2 className="text-sm sm:text-base font-bold text-[var(--text-primary)]">
              Explore Common Clinical Questions
            </h2>
          </div>
          <span className="text-xs text-[var(--text-muted)]">Click any question to ask AI</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {CLINICAL_SAMPLE_QUESTIONS.map((item, idx) => (
            <button
              key={idx}
              onClick={() => handleLaunchChat(item.q)}
              className="text-left p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] hover:border-blue-400/40 hover:bg-[var(--bg-surface)] transition-all duration-200 text-xs flex items-center justify-between gap-3 group"
            >
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-blue-500 block mb-1">
                  {item.category}
                </span>
                <span className="font-semibold text-[var(--text-primary)] group-hover:text-blue-500 transition-colors">
                  {item.q}
                </span>
              </div>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-blue-500 group-hover:translate-x-0.5 transition-all shrink-0" />
            </button>
          ))}
        </div>
      </div>

      {/* Clinical Safety & Principles */}
      <div className="rounded-2xl sci-card p-6 border border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-4">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-blue-500" />
          <h2 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Clinical Safety & Evidence Rules
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          {CLINICAL_SAFETY_PRINCIPLES.map((principle, idx) => (
            <div
              key={idx}
              className="p-4 rounded-xl bg-[var(--bg-surface-muted)] border border-[var(--border-subtle)] space-y-1.5"
            >
              <h4 className="text-xs font-bold text-[var(--text-primary)]">
                {principle.title}
              </h4>
              <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                {principle.desc}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Clinical Disclaimer Box */}
      <div className="p-4 rounded-2xl bg-amber-500/10 border border-amber-400/30 text-amber-900 dark:text-amber-200 text-xs flex items-start gap-3 backdrop-blur-sm">
        <AlertCircle className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold block text-[var(--text-primary)]">
            Medical Disclaimer & Clinical Boundaries
          </span>
          <p className="leading-relaxed text-[var(--text-secondary)]">
            The Medical AI Assistant provides educational clinical concepts, medical literature summaries, and symptom education. It is not an automated medical diagnostic tool and does not establish a physician-patient relationship. In acute medical distress or emergencies, contact emergency medical services immediately.
          </p>
        </div>
      </div>
    </div>
  );
};
