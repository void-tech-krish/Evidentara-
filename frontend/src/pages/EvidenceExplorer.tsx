import React, { useState, useEffect } from 'react';
import {
  Search,
  Database,
  ExternalLink,
  Layers,
  Sparkles,
  AlertTriangle,
  Cpu,
  Clock,
  BookOpen,
  Filter,
  FileText,
  Activity,
  ArrowRight,
} from 'lucide-react';
import { api } from '../services/api';
import { DomainType } from '../types/chat';
import {
  RetrievalMethodType,
  RetrievedEvidenceItem,
  RetrievalStatusResponse,
} from '../types/retrieval';

export const EvidenceExplorer: React.FC = () => {
  const [query, setQuery] = useState('');
  const [domain, setDomain] = useState<DomainType>('medical');
  const [method, setMethod] = useState<RetrievalMethodType>('hybrid');
  const [topK, setTopK] = useState<number>(5);

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<RetrievedEvidenceItem[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [totalResults, setTotalResults] = useState<number>(0);
  const [hasSearched, setHasSearched] = useState(false);

  const [indexStatus, setIndexStatus] = useState<RetrievalStatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(true);

  useEffect(() => {
    async function fetchStatus() {
      try {
        const data = await api.getRetrievalStatus();
        setIndexStatus(data);
      } catch (err) {
        console.warn('Failed to load retrieval index status', err);
      } finally {
        setStatusLoading(false);
      }
    }
    fetchStatus();
  }, []);

  const handleSearch = async (e?: React.FormEvent, sampleQuery?: string) => {
    if (e) e.preventDefault();
    const searchQuery = (sampleQuery ?? query).trim();
    if (!searchQuery) return;

    if (sampleQuery) {
      setQuery(sampleQuery);
    }

    setIsLoading(true);
    setError(null);
    setHasSearched(true);

    try {
      const response = await api.retrieveEvidence(searchQuery, domain, method, topK);
      setResults(response.results);
      setLatency(response.duration_seconds);
      setTotalResults(response.total_results);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Evidence retrieval failed.';
      setError(msg);
      setResults([]);
    } finally {
      setIsLoading(false);
    }
  };

  const sampleQueries = {
    medical: [
      'Adult Acute Lymphoblastic Leukemia symptoms and prognosis',
      'What are the complications of untreated hypertension?',
      'Management of gestational diabetes mellitus',
    ],
    biomedical: [
      'Which 2 medications are included in the Qsymia pill?',
      'Is sonidegib effective for basal cell carcinoma?',
      'What is the function of the exosome in RNA degradation?',
    ],
    mixed: [
      'BRCA1 mutation mechanisms and therapeutic PARP inhibition',
      'Immunotherapy efficacy in advanced metastatic melanoma',
      'KRAS G12C inhibitors in colorectal cancer',
    ],
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto pb-12">
      {/* Top Banner / Breadcrumb */}
      <div className="bg-gradient-to-r from-slate-900 via-indigo-950 to-slate-900 border border-slate-800 rounded-2xl p-6 text-white shadow-xl relative overflow-hidden">
        <div className="absolute top-0 right-0 p-8 opacity-10 pointer-events-none">
          <Database className="w-64 h-64 text-indigo-400" />
        </div>

        <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/20 text-indigo-300 text-xs font-semibold uppercase tracking-wider mb-3 border border-indigo-500/30">
              <Sparkles className="w-3.5 h-3.5" /> Phase 3: Hybrid Retrieval Engine
            </div>
            <h1 className="text-2xl md:text-3xl font-extrabold text-white tracking-tight">
              Evidence Explorer
            </h1>
            <p className="text-sm md:text-base text-slate-300 mt-1 max-w-2xl">
              Inspect multi-domain evidence passages retrieved via Okapi BM25 keyword matching,
              dense FAISS cosine semantic search, and Reciprocal Rank Fusion (RRF).
            </p>
          </div>

          {/* Quick Index Metrics Badge */}
          <div className="bg-slate-800/80 backdrop-blur-sm border border-slate-700/80 rounded-xl p-3.5 min-w-[240px] text-xs space-y-1.5 shrink-0">
            <div className="flex items-center justify-between text-slate-400">
              <span className="flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-indigo-400" /> Compute Device:
              </span>
              <span className="font-mono font-semibold text-slate-200">
                {indexStatus?.active_device?.toUpperCase() || 'CPU'}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-400">
              <span className="flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5 text-blue-400" /> Medical Chunks:
              </span>
              <span className="font-mono font-semibold text-blue-300">
                {statusLoading ? '...' : (indexStatus?.medical.chunk_count?.toLocaleString() || '22,661')}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-400">
              <span className="flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5 text-emerald-400" /> Biomedical Chunks:
              </span>
              <span className="font-mono font-semibold text-emerald-300">
                {statusLoading ? '...' : (indexStatus?.biomedical.chunk_count?.toLocaleString() || '1,303')}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Research Notice Alert */}
      <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 flex items-start gap-3.5 text-amber-200 text-xs md:text-sm">
        <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold text-amber-300">Phase 3 Retrieval Scope:</span>{' '}
          This explorer displays raw and ranked evidence chunks directly from the local FAISS and BM25 indexes.
          LLM-based answer generation (via configured external API providers) and factual claim verification (Phase 4)
          are intentionally disabled in this module to allow rigorous standalone retrieval analysis.
        </div>
      </div>

      {/* Main Search Panel */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-md space-y-5">
        <form onSubmit={handleSearch} className="space-y-4">
          {/* Query Input */}
          <div className="relative">
            <Search className="w-5 h-5 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search medical symptoms, clinical guidelines, genes, or pharmacology..."
              className="w-full pl-12 pr-28 py-3.5 bg-slate-950 border border-slate-700 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 text-sm md:text-base font-normal shadow-inner"
            />
            <button
              type="submit"
              disabled={isLoading || !query.trim()}
              className="absolute right-2 top-1/2 -translate-y-1/2 px-5 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg font-medium text-sm transition-colors flex items-center gap-1.5 shadow"
            >
              {isLoading ? (
                <>
                  <Activity className="w-4 h-4 animate-spin" />
                  <span>Searching</span>
                </>
              ) : (
                <>
                  <span>Retrieve</span>
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </div>

          {/* Filter Controls Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
            {/* Domain Selector */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5 text-indigo-400" /> Corpus Domain
              </label>
              <div className="grid grid-cols-3 gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800">
                {(['medical', 'biomedical', 'mixed'] as DomainType[]).map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setDomain(d)}
                    className={`py-1.5 px-2 rounded-md text-xs font-medium capitalize transition-all ${
                      domain === d
                        ? 'bg-indigo-600 text-white shadow'
                        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                    }`}
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>

            {/* Retrieval Method */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                <Filter className="w-3.5 h-3.5 text-blue-400" /> Retrieval Method
              </label>
              <div className="grid grid-cols-3 gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800">
                {[
                  { id: 'hybrid', label: 'Hybrid (RRF)' },
                  { id: 'dense', label: 'Dense (FAISS)' },
                  { id: 'bm25', label: 'BM25 (Okapi)' },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMethod(m.id as RetrievalMethodType)}
                    className={`py-1.5 px-2 rounded-md text-xs font-medium transition-all ${
                      method === m.id
                        ? 'bg-blue-600 text-white shadow'
                        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Top-K Selector */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-emerald-400" /> Top Evidence Candidates
              </label>
              <div className="grid grid-cols-4 gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800">
                {[3, 5, 10, 15].map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setTopK(k)}
                    className={`py-1.5 px-2 rounded-md text-xs font-medium transition-all ${
                      topK === k
                        ? 'bg-emerald-600 text-white shadow'
                        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                    }`}
                  >
                    K = {k}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </form>

        {/* Query Suggestions */}
        <div className="pt-2 border-t border-slate-800/80">
          <div className="text-xs text-slate-400 mb-2 font-medium">Sample Research Inquiries:</div>
          <div className="flex flex-wrap gap-2">
            {sampleQueries[domain].map((q, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => handleSearch(undefined, q)}
                className="text-xs bg-slate-800/60 hover:bg-slate-800 text-slate-300 hover:text-white px-3 py-1.5 rounded-lg border border-slate-700/60 transition-colors flex items-center gap-1.5"
              >
                <BookOpen className="w-3 h-3 text-slate-400" />
                <span>{q}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Results Header / Meta */}
      {hasSearched && (
        <div className="flex items-center justify-between px-1 text-sm text-slate-400">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-200">
              {isLoading ? 'Retrieving candidates...' : `${totalResults} Evidence Candidates`}
            </span>
            <span className="text-slate-600">•</span>
            <span className="capitalize">{domain} Domain</span>
            <span className="text-slate-600">•</span>
            <span className="font-mono uppercase text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">
              {method}
            </span>
          </div>

          {latency !== null && !isLoading && (
            <div className="flex items-center gap-1 text-xs text-slate-400 font-mono">
              <Clock className="w-3.5 h-3.5 text-slate-400" />
              <span>{latency.toFixed(4)}s</span>
            </div>
          )}
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-4 text-rose-300 text-sm flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-rose-200">Retrieval Error</div>
            <div>{error}</div>
          </div>
        </div>
      )}

      {/* Loading Skeletons */}
      {isLoading && (
        <div className="space-y-4">
          {[1, 2, 3].map((n) => (
            <div
              key={n}
              className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3 animate-pulse"
            >
              <div className="flex items-center justify-between">
                <div className="h-4 bg-slate-800 rounded w-1/4"></div>
                <div className="h-4 bg-slate-800 rounded w-16"></div>
              </div>
              <div className="h-5 bg-slate-800 rounded w-3/4"></div>
              <div className="space-y-2 pt-2">
                <div className="h-3.5 bg-slate-800/80 rounded w-full"></div>
                <div className="h-3.5 bg-slate-800/80 rounded w-5/6"></div>
                <div className="h-3.5 bg-slate-800/80 rounded w-2/3"></div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Empty State */}
      {!isLoading && hasSearched && results.length === 0 && !error && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-12 text-center text-slate-400 space-y-3">
          <Search className="w-12 h-12 mx-auto text-slate-600" />
          <h3 className="text-base font-semibold text-slate-200">No matching evidence chunks</h3>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            Try adjusting your search terms, changing the retrieval method to Hybrid, or broadening the corpus domain.
          </p>
        </div>
      )}

      {/* Ranked Evidence Cards List */}
      {!isLoading && results.length > 0 && (
        <div className="space-y-4">
          {results.map((item, idx) => {
            const isMedical = item.domain === 'medical';
            return (
              <div
                key={item.chunk_id || idx}
                className="bg-slate-900 border border-slate-800 hover:border-slate-700 transition-all rounded-xl p-5 shadow-sm space-y-3 relative group"
              >
                {/* Card Top Metadata Bar */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                  <div className="flex items-center gap-2">
                    {/* Rank Badge */}
                    <span className="inline-flex items-center justify-center w-7 h-7 rounded-lg bg-slate-800 text-slate-200 font-mono font-bold text-xs border border-slate-700">
                      #{item.rank}
                    </span>

                    {/* Domain Badge */}
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-semibold uppercase tracking-wider border ${
                        isMedical
                          ? 'bg-blue-950/80 text-blue-400 border-blue-800/60'
                          : 'bg-emerald-950/80 text-emerald-400 border-emerald-800/60'
                      }`}
                    >
                      {item.domain}
                    </span>

                    {/* Source Dataset Badge */}
                    {item.source_name && (
                      <span className="text-xs text-slate-400 font-medium">
                        {item.source_name}
                      </span>
                    )}

                    {/* PMID Badge */}
                    {item.pmid && (
                      <a
                        href={`https://pubmed.ncbi.nlm.nih.gov/${item.pmid}/`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-purple-950/60 text-purple-300 border border-purple-800/50 hover:bg-purple-900/60 transition-colors"
                      >
                        PMID: {item.pmid}
                        <ExternalLink className="w-2.5 h-2.5" />
                      </a>
                    )}
                  </div>

                  {/* Score Badges */}
                  <div className="flex items-center gap-2 font-mono text-xs">
                    {item.bm25_score !== undefined && item.bm25_score !== null && (
                      <span className="text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                        BM25: {item.bm25_score.toFixed(3)}
                      </span>
                    )}
                    {item.dense_score !== undefined && item.dense_score !== null && (
                      <span className="text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                        Dense: {item.dense_score.toFixed(3)}
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1 bg-indigo-950/80 text-indigo-300 border border-indigo-800/60 px-2.5 py-0.5 rounded font-semibold">
                      Score: {item.score.toFixed(4)}
                    </span>
                  </div>
                </div>

                {/* Document Title Header */}
                <div className="flex items-start justify-between gap-3">
                  <h3 className="text-base font-semibold text-slate-100 group-hover:text-indigo-300 transition-colors">
                    {item.title || 'Untitled Passage'}
                  </h3>

                  {item.source_url && (
                    <a
                      href={item.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-slate-400 hover:text-indigo-400 transition-colors shrink-0 p-1"
                      title="View primary source document"
                    >
                      <ExternalLink className="w-4 h-4" />
                    </a>
                  )}
                </div>

                {/* Evidence Passage Snippet */}
                <div className="bg-slate-950/80 rounded-lg p-3.5 border border-slate-800/80 text-slate-200 text-sm leading-relaxed font-normal whitespace-pre-line selection:bg-indigo-900 selection:text-white">
                  {item.snippet}
                </div>

                {/* Card Footer Technical Identifiers */}
                <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
                  <div className="flex items-center gap-3">
                    <span className="font-mono">Chunk ID: {item.chunk_id}</span>
                    <span className="text-slate-700">•</span>
                    <span className="font-mono">Doc ID: {item.document_id}</span>
                  </div>

                  {item.interleaved_rank && (
                    <span className="text-indigo-400 font-medium">
                      Interleaved Global Rank #{item.interleaved_rank}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
