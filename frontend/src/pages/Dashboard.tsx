import React from 'react';
import { DomainCard } from '../components/dashboard/DomainCard';
import { OrganSystemsGallery } from '../components/dashboard/OrganSystemsGallery';
import { HealthyLifestyleGuide } from '../components/dashboard/HealthyLifestyleGuide';
import { MedicalBasics } from '../components/dashboard/MedicalBasics';
import { HeartAnatomy } from '../components/illustrations/HeartAnatomy';
import {
  MessageSquareText,
  BookOpen,
  ArrowRight,
  ShieldCheck,
  Heart,
} from 'lucide-react';
import { Link } from 'react-router-dom';

export const Dashboard: React.FC = () => {
  return (
    <div className="space-y-10 max-w-7xl mx-auto">
      {/* Futuristic Medical & Health Hero Section */}
      <section className="relative rounded-3xl sci-card p-8 sm:p-10 overflow-hidden border border-[var(--border-subtle)] sci-grid-bg">
        {/* Subtle backdrop glow */}
        <div className="absolute top-0 right-0 w-[500px] h-[500px] bg-gradient-to-bl from-rose-500/15 via-cyan-500/10 to-transparent rounded-full blur-3xl pointer-events-none" />

        <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-8 space-y-4">
            {/* Health Platform Badge */}
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-rose-500/10 dark:bg-rose-500/15 text-rose-600 dark:text-rose-400 border border-rose-400/30 text-xs font-semibold backdrop-blur-sm">
              <Heart className="w-3.5 h-3.5 text-rose-500 fill-rose-500/20" />
              <span>Cardiovascular & Clinical Health Intelligence</span>
            </div>

            <h1 className="text-3xl sm:text-4xl md:text-5xl font-black tracking-tight text-[var(--text-primary)] leading-tight">
              Empower Your Health with{' '}
              <span className="bg-gradient-to-r from-rose-500 via-pink-500 to-cyan-400 bg-clip-text text-transparent">
                Evidentara
              </span>
            </h1>

            <p className="text-sm sm:text-base text-[var(--text-secondary)] leading-relaxed max-w-2xl">
              Explore vital organ physiology, interactive cardiovascular and anatomical diagrams, evidence-based wellness habits, and clinical AI assistants for symptoms, medications, and biomedical sciences.
            </p>

            {/* Quick Actions */}
            <div className="flex flex-wrap gap-3 pt-3">
              <Link
                to="/chat"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs sm:text-sm font-semibold text-white bg-gradient-to-r from-rose-500 to-cyan-600 hover:from-rose-400 hover:to-cyan-500 shadow-md shadow-rose-500/20 transition-all duration-200 hover:scale-[1.02]"
              >
                <MessageSquareText className="w-4 h-4" />
                <span>Ask Health Assistant</span>
                <ArrowRight className="w-3.5 h-3.5 ml-0.5" />
              </Link>
              <Link
                to="/medical"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs sm:text-sm font-semibold text-[var(--text-primary)] bg-[var(--bg-surface-muted)] hover:bg-[var(--bg-surface)] border border-[var(--border-subtle)] transition-all duration-200 hover:border-blue-400/40"
              >
                <BookOpen className="w-4 h-4 text-blue-500" />
                <span>Clinical Medicine Guide</span>
              </Link>
              <Link
                to="/biomedical"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs sm:text-sm font-semibold text-[var(--text-primary)] bg-[var(--bg-surface-muted)] hover:bg-[var(--bg-surface)] border border-[var(--border-subtle)] transition-all duration-200 hover:border-teal-400/40"
              >
                <BookOpen className="w-4 h-4 text-teal-500" />
                <span>Biomedical & Pharmacology</span>
              </Link>
            </div>
          </div>

          {/* Right SVG Illustration (Cardiovascular Heart Anatomy with EKG Pulse) */}
          <div className="lg:col-span-4 hidden lg:flex justify-center items-center relative">
            <div className="relative p-3 rounded-3xl bg-[var(--bg-surface)]/70 backdrop-blur-md border border-[var(--border-subtle)] shadow-xl">
              <HeartAnatomy width={220} height={220} className="relative z-10 drop-shadow-[0_0_25px_rgba(244,63,94,0.35)]" />
              <div className="absolute -inset-4 bg-gradient-to-t from-rose-500/10 via-cyan-500/10 to-transparent rounded-full blur-2xl -z-0" />
            </div>
          </div>
        </div>
      </section>

      {/* Human Organ Systems & Vital Physiology Gallery */}
      <OrganSystemsGallery />

      {/* Everyday Healthy Lifestyle & Wellness Guide */}
      <HealthyLifestyleGuide />

      {/* Everyday Medical Knowledge & Vital Signs */}
      <MedicalBasics />

      {/* Two Specialized AI Knowledge Exploration Cards */}
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-cyan-500" />
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider">
            Explore Medical & Biomedical AI Domains
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <DomainCard
            domain="medical"
            title="Medical AI Assistant"
            subtitle="Clinical Health, Symptoms, & Preventive Education"
            description="Explore patient-centered medical knowledge, understanding common symptoms, diagnostic guidelines, and evidence-based clinical insights."
            promptMode="Clinical safety, symptom guidance, and evidence reference"
            knowledgeSources={[
              'MedQuAD (11,596 validated documents across 12 NIH institutes)',
              'Cancer.gov, MedlinePlus, NIDDK, and NINDS clinical compendia',
              'Evidence-grounded medical question answering',
            ]}
            documentCount={11596}
            qaCount={11065}
            coverageNote="Comprehensive clinical knowledge base covering 37 medical question categories."
            linkTo="/medical"
          />

          <DomainCard
            domain="biomedical"
            title="Biomedical AI Assistant"
            subtitle="Molecular Biology, Pharmacology, & Genetics"
            description="Investigate biological mechanisms, drug compositions, molecular pathways, and peer-reviewed scientific literature."
            promptMode="Biochemical pathways, drug mechanisms, and molecular accuracy"
            knowledgeSources={[
              'BioASQ Evidence Snippets & PubMed targeted literature',
              'Pharmacological compositions and mechanism of action',
              'Biomedical literature and genomic references',
            ]}
            documentCount="580+ Papers"
            qaCount="Biomedical Benchmarks"
            coverageNote="Literature-grounded biomedical research assistant with context-aware claim verification."
            linkTo="/biomedical"
          />
        </div>
      </div>
    </div>
  );
};
