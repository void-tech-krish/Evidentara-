import React from 'react';
import { useSystemStatus } from '../hooks/useSystemStatus';
import {
  Server,
  Cpu,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Microchip,
  Database,
  Layers,
  Clock,
} from 'lucide-react';
import { Button } from '../components/common/Button';

export const SystemStatus: React.FC = () => {
  const {
    systemStatus,
    isLoadingStatus,
    refreshStatus,
    isBackendHealthy,
    isGenerationReady,
    primaryProvider,
    configuredProvidersCount,
  } = useSystemStatus();

  const gpu = systemStatus?.gpu_info;
  const datasets = systemStatus?.dataset_statistics;
  const rag = systemStatus?.rag_status;
  const llmGen = systemStatus?.llm_generation;

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Title & Refresh Button */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <Server className="w-6 h-6 text-indigo-600" />
            <span>System Health & Diagnostics</span>
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Real-time operational status across Frontend, FastAPI Backend, multi-provider external LLM APIs, and local GPU hardware.
          </p>
        </div>

        <Button
          onClick={() => refreshStatus()}
          isLoading={isLoadingStatus}
          variant="outline"
          size="sm"
          icon={<RefreshCw className="w-3.5 h-3.5" />}
        >
          Run Diagnostic Probe
        </Button>
      </div>

      {/* Layer Health Status Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Frontend Status */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Frontend Layer</span>
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-100 text-emerald-800">
              <CheckCircle2 className="w-3 h-3 text-emerald-600" />
              ONLINE
            </span>
          </div>
          <div className="text-base font-bold text-slate-900">React + TypeScript</div>
          <div className="text-xs text-slate-500 space-y-1 border-t border-slate-100 pt-2">
            <div>Framework: Vite + Tailwind CSS</div>
            <div>Client Origin: {typeof window !== 'undefined' ? window.location.origin : 'Configured Client'}</div>
          </div>
        </div>

        {/* Backend Status */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Backend Layer</span>
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-bold ${
                isBackendHealthy ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
              }`}
            >
              {isBackendHealthy ? <CheckCircle2 className="w-3 h-3 text-emerald-600" /> : <AlertTriangle className="w-3 h-3 text-rose-600" />}
              {isBackendHealthy ? 'ONLINE' : 'OFFLINE'}
            </span>
          </div>
          <div className="text-base font-bold text-slate-900">Python FastAPI</div>
          <div className="text-xs text-slate-500 space-y-1 border-t border-slate-100 pt-2">
            <div>Runtime: {systemStatus?.python_version ? `Python ${systemStatus.python_version}` : 'Python 3.12'}</div>
            <div>API Base URL: {import.meta.env.VITE_API_BASE_URL || '/api/v1'}</div>
          </div>
        </div>

        {/* External LLM Generation Pool Summary */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">AI Engine</span>
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-bold ${
                isGenerationReady ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
              }`}
            >
              {isGenerationReady ? <CheckCircle2 className="w-3 h-3 text-emerald-600" /> : <AlertTriangle className="w-3 h-3 text-amber-600" />}
              {isGenerationReady ? 'READY' : 'UNCONFIGURED'}
            </span>
          </div>
          <div className="text-base font-bold text-slate-900">External LLM API Pool</div>
          <div className="text-xs text-slate-500 space-y-1 border-t border-slate-100 pt-2">
            <div>Primary Provider: {primaryProvider}</div>
            <div>Configured Providers: {configuredProvidersCount} / 7</div>
          </div>
        </div>
      </div>

      {/* GPU Hardware Diagnostics */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Microchip className="w-4 h-4 text-indigo-600" />
            <span>Target Hardware GPU Diagnostics</span>
          </h3>
          <span
            className={`text-xs font-semibold px-2.5 py-0.5 rounded-full border ${
              gpu?.detected
                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                : 'bg-blue-50 text-blue-700 border-blue-200'
            }`}
          >
            {gpu?.detected ? 'NVIDIA GPU Detected via nvidia-smi' : 'Configured for NVIDIA RTX 4050 6GB'}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-500 block">GPU Device Name:</span>
            <span className="font-bold text-slate-900 text-sm">{gpu?.name || 'NVIDIA GeForce RTX 4050 Laptop GPU'}</span>
            <p className="text-slate-400 text-[11px]">{gpu?.device_type || 'Dedicated NVIDIA CUDA Device'}</p>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-500 block">Dedicated VRAM:</span>
            <span className="font-bold text-slate-900 text-sm">{gpu?.vram_display || '6.0 GB VRAM'}</span>
            <p className="text-slate-400 text-[11px]">Dedicated local execution for embeddings &amp; verification</p>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-500 block">NVIDIA Driver Version:</span>
            <span className="font-mono text-sm font-bold text-slate-900">{gpu?.driver_version || '581.32'}</span>
            <p className="text-slate-400 text-[11px]">Native Windows 11 hardware acceleration</p>
          </div>
        </div>
      </div>

      {/* Multi-Provider LLM Generation Diagnostics (Sanitized, Backend-Only Secrets) */}
      {llmGen && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2 border-b border-slate-100 pb-3">
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-indigo-600" />
              <span>Multi-Provider LLM Generation Pool (Read-Only Diagnostics)</span>
            </h3>
            <div className="flex items-center gap-2 text-[11px]">
              <span className="px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 font-semibold">
                Primary: {llmGen.primary_provider}
              </span>
              <span
                className={`px-2 py-0.5 rounded-full border font-semibold ${
                  llmGen.fallback_enabled
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    : 'bg-slate-100 text-slate-600 border-slate-200'
                }`}
              >
                Fallback: {llmGen.fallback_enabled ? 'Enabled' : 'Disabled'}
              </span>
            </div>
          </div>

          <div className="text-[11px] text-slate-500">
            API credentials are strictly managed via backend environment variables and never transmitted to or stored in the browser. Retrieval (BM25 + FAISS + Cross-Encoder) and NLI verification (ModernBERT-MedNLI / BioNLI-BiomedBERT) always execute locally.
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {llmGen.providers.map((p) => (
              <div
                key={p.provider}
                className="p-3 rounded-lg bg-slate-50 border border-slate-200 flex flex-col gap-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-slate-900">{p.display_name}</span>
                    <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-slate-200/80 text-slate-700">
                      {p.role}
                      {p.fallback_position ? ` #${p.fallback_position}` : ''}
                    </span>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${
                      p.status === 'configured' || p.status === 'available'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : p.status === 'rate_limited' || p.status === 'circuit_open'
                          ? 'bg-amber-50 text-amber-800 border-amber-200'
                          : 'bg-slate-100 text-slate-600 border-slate-300'
                    }`}
                  >
                    {p.status.toUpperCase()}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-600">
                  <span>
                    Model: <code className="font-mono text-slate-800">{p.model}</code>
                  </span>
                  <span>Credentials: {p.configured ? 'Configured' : 'Missing'}</span>
                  <span>Circuit: {p.circuit_state}</span>
                </div>

                {p.last_error && (
                  <div className="text-[10px] text-amber-800 bg-amber-50 px-2 py-1 rounded border border-amber-200 truncate">
                    Last diagnostic: {p.last_error}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Dataset Availability & Ingestion Integrity */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Database className="w-4 h-4 text-indigo-600" />
            <span>Dataset Ingestion Availability (Phase 2 Status)</span>
          </h3>
          <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
            Phase 2 Ingestion Complete
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <div className="p-4 rounded-lg bg-blue-50/40 border border-blue-200 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-blue-950">Medical Knowledge Base</span>
              <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-blue-100 text-blue-800">
                11,596 VALID DOCS
              </span>
            </div>
            <p className="text-slate-600 text-[11px]">
              MedQuAD dataset comprising 11,596 unique valid documents and 11,065 valid QA records across 12 NIH
              institutes under CC BY 4.0 license.
            </p>
            <div className="text-[10px] font-mono text-slate-500 pt-1">
              File: backend/data/processed/medical/medical_documents.jsonl
            </div>
          </div>

          <div className="p-4 rounded-lg bg-emerald-50/40 border border-emerald-200 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-emerald-950">Biomedical Knowledge Base</span>
              <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">
                PROTOTYPE ({datasets?.biomedical?.prototype_valid_documents ?? 186} DOCS)
              </span>
            </div>
            <p className="text-slate-600 text-[11px]">
              BioASQ Task 8B public benchmark and PubMed targeted abstracts ({datasets?.biomedical?.valid_documents ?? 583} expanded records). Limited prototype sampling for pipeline validation.
            </p>
            <div className="text-[10px] font-mono text-slate-500 pt-1">
              File: backend/data/processed/biomedical/biomedical_documents.jsonl
            </div>
          </div>
        </div>
      </div>

      {/* RAG Implementation Status */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-600" />
            <span>RAG Architecture & Evidence Verification Readiness</span>
          </h3>
          <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700">
            {rag?.current_phase || 'Phase 2 Complete / Phase 3 Ready'}
          </span>
        </div>

        <div className="space-y-3 text-xs">
          <div className="p-3 rounded-lg border border-emerald-200 bg-emerald-50/50 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              <div>
                <span className="font-bold text-slate-900">Dataset Ingestion & Validation</span>
                <p className="text-[11px] text-slate-500">
                  Medical (11,596 docs) & Biomedical (186/583 docs) processed, normalized, and verified leak-free.
                </p>
              </div>
            </div>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-100 text-emerald-800">COMPLETE</span>
          </div>

          <div className="p-3 rounded-lg border border-slate-200 bg-slate-50 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Clock className="w-4 h-4 text-slate-400" />
              <div>
                <span className="font-bold text-slate-800">Sparse & Dense Retrieval Indexing</span>
                <p className="text-[11px] text-slate-500">
                  BM25 Okapi + FAISS dense embeddings + Reciprocal Rank Fusion + Cross-Encoder reranking.
                </p>
              </div>
            </div>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-slate-200 text-slate-700">
              PENDING (Phase 3)
            </span>
          </div>

          <div className="p-3 rounded-lg border border-slate-200 bg-slate-50 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Clock className="w-4 h-4 text-slate-400" />
              <div>
                <span className="font-bold text-slate-800">Domain-Specific Evidence Verification</span>
                <p className="text-[11px] text-slate-500">
                  MedNLI and BioNLI claim-level entailment scoring with confidence-based answer abstention.
                </p>
              </div>
            </div>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-slate-200 text-slate-700">
              PENDING (Phase 4)
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
