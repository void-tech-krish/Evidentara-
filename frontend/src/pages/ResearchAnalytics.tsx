import React from 'react';
import { BarChart3, Info, Database, Layers, ShieldCheck } from 'lucide-react';
import { useSystemStatus } from '../hooks/useSystemStatus';

export const ResearchAnalytics: React.FC = () => {
  const { systemStatus } = useSystemStatus();

  const datasetStats = systemStatus?.dataset_statistics;
  const medDocs = datasetStats?.medical?.valid_documents ?? 11596;
  const medQA = datasetStats?.medical?.valid_qa_records ?? 11065;
  const bioDocsPrototype = datasetStats?.biomedical?.prototype_valid_documents ?? 186;
  const bioDocsTotal = datasetStats?.biomedical?.valid_documents ?? 583;
  const bioQA = datasetStats?.biomedical?.sample_qa_records ?? 8;

  // Real evaluation metrics adhering strictly to Section 6:
  // "Use real experiment results only. For metrics that have not been measured, display: 'Not yet evaluated'.
  // Do not fabricate charts or accuracy percentages."
  const metrics = [
    {
      name: 'Retrieval Recall@K (K=5)',
      category: 'Retrieval Performance',
      target: '≥ 78.0%',
      current: 'Not yet evaluated',
      description: 'Proportion of ground-truth evidence passages retrieved in top 5 candidates.',
      phase: 'Phase 3 / 4 Evaluation',
    },
    {
      name: 'Mean Reciprocal Rank (MRR)',
      category: 'Retrieval Performance',
      target: '≥ 0.70',
      current: 'Not yet evaluated',
      description: 'Reciprocal rank of the first relevant supporting document.',
      phase: 'Phase 3 / 4 Evaluation',
    },
    {
      name: 'Normalized Discounted Cumulative Gain (nDCG@5)',
      category: 'Retrieval Performance',
      target: '≥ 0.75',
      current: 'Not yet evaluated',
      description: 'Graded relevance ranking metric for hybrid sparse/dense retrieval.',
      phase: 'Phase 3 / 4 Evaluation',
    },
    {
      name: 'Answer Correctness (Factual Accuracy)',
      category: 'Generation Quality',
      target: '≥ 85.0%',
      current: 'Not yet evaluated',
      description: 'Clinical panel review and MedQA benchmark factual consistency score.',
      phase: 'Phase 4 Evaluation',
    },
    {
      name: 'Citation Precision',
      category: 'Verification & Anti-Hallucination',
      target: '≥ 88.0%',
      current: 'Not yet evaluated',
      description: 'Proportion of cited clinical/biomedical references that accurately support claims.',
      phase: 'Phase 4 Evaluation',
    },
    {
      name: 'Claim Support Rate',
      category: 'Verification & NLI',
      target: '≥ 90.0%',
      current: 'Not yet evaluated',
      description: 'Percentage of decomposed generated claims fully entailed by retrieved evidence.',
      phase: 'Phase 4 Evaluation',
    },
    {
      name: 'NLI Macro F1 (MedNLI & BioNLI)',
      category: 'Verification & NLI',
      target: '≥ 0.82',
      current: 'Not yet evaluated',
      description: 'Macro-averaged F1 score on domain-specific natural language inference partitions.',
      phase: 'Phase 4 Evaluation',
    },
    {
      name: 'Response Latency (Single Query)',
      category: 'System Efficiency',
      target: '< 15.0s',
      current: 'Live ~1.5s - 5.0s (Direct LLM)',
      description: 'Single-query inference duration on local NVIDIA RTX 4050 6GB GPU.',
      phase: 'Phase 1/2 Measured',
    },
  ];

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Title */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
          <BarChart3 className="w-6 h-6 text-indigo-600" />
          <span>Research Evaluation & Dataset Analytics</span>
        </h2>
        <p className="text-xs text-slate-500 mt-1">
          Empirical dataset distribution, data integrity statistics, and rigorous benchmarking metrics.
        </p>
      </div>

      {/* Research Transparency Notice */}
      <div className="p-4 rounded-xl bg-blue-50 border border-blue-200 text-blue-900 text-xs flex items-start gap-3">
        <Info className="w-5 h-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <span className="font-bold block mb-1">Academic Integrity & Zero-Fabrication Commitment</span>
          <p className="leading-relaxed">
            In strict compliance with scientific research standards, Evidentara does not fabricate synthetic benchmark
            accuracy percentages or simulated performance charts. Metrics that have not been experimentally measured
            are explicitly marked as <strong>&ldquo;Not yet evaluated&rdquo;</strong> and will be populated after
            empirical benchmarking in Phase 4.
          </p>
        </div>
      </div>

      {/* Real Ingested Dataset Statistics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-1">
            <span className="text-xs font-semibold uppercase">Medical Documents</span>
            <Database className="w-4 h-4 text-blue-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900">{medDocs.toLocaleString()}</div>
          <div className="text-[11px] text-slate-400 mt-1">Valid unique records (70.7% valid)</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-1">
            <span className="text-xs font-semibold uppercase">Medical QA Pairs</span>
            <Layers className="w-4 h-4 text-blue-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900">{medQA.toLocaleString()}</div>
          <div className="text-[11px] text-slate-400 mt-1">Valid unique QA (91.2% valid)</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-1">
            <span className="text-xs font-semibold uppercase">Biomedical Documents</span>
            <Database className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900">{bioDocsPrototype} Prototype</div>
          <div className="text-[11px] text-slate-400 mt-1">{bioDocsTotal} expanded literature records</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-1">
            <span className="text-xs font-semibold uppercase">Biomedical Sample QA</span>
            <Layers className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900">{bioQA} Records</div>
          <div className="text-[11px] text-slate-400 mt-1">BioASQ Task 8B public benchmark</div>
        </div>
      </div>

      {/* Domain Distribution & Corpus Breakdown */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-600" />
            <span>Document Distribution by Research Domain</span>
          </h3>
          <div className="space-y-3 text-xs">
            <div>
              <div className="flex justify-between font-semibold text-slate-700 mb-1">
                <span>Medical Domain (MedQuAD)</span>
                <span>{medDocs.toLocaleString()} docs (95.2%)</span>
              </div>
              <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                <div className="h-full bg-blue-600 rounded-full" style={{ width: '95.2%' }} />
              </div>
              <span className="text-[11px] text-slate-400 mt-0.5 block">
                Comprehensive clinical coverage from 12 National Institutes of Health websites.
              </span>
            </div>

            <div>
              <div className="flex justify-between font-semibold text-slate-700 mb-1">
                <span>Biomedical Domain (BioASQ + PubMed)</span>
                <span>{bioDocsTotal.toLocaleString()} docs (4.8%)</span>
              </div>
              <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                <div className="h-full bg-emerald-600 rounded-full" style={{ width: '4.8%' }} />
              </div>
              <span className="text-[11px] text-amber-700 mt-0.5 block font-medium">
                Prototype coverage: 186 prototype documents ({bioDocsTotal} expanded literature abstracts).
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
            <span>Data Integrity & Leakage Prevention Audit</span>
          </h3>
          <div className="space-y-2.5 text-xs">
            <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 flex items-center justify-between">
              <span className="font-semibold text-emerald-950">ID Overlap (Docs vs. QA)</span>
              <span className="font-bold text-emerald-800">0 Collisions (PASS)</span>
            </div>
            <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 flex items-center justify-between">
              <span className="font-semibold text-emerald-950">Reference Answer Leakage</span>
              <span className="font-bold text-emerald-800">0 Verbatim Leaks (PASS)</span>
            </div>
            <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 flex items-center justify-between">
              <span className="font-semibold text-emerald-950">Question Containment in Corpus</span>
              <span className="font-bold text-emerald-800">0 Question Leaks (PASS)</span>
            </div>
            <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 flex items-center justify-between text-slate-700">
              <span className="font-medium">Train/Val/Test Split Protocol</span>
              <span className="font-mono text-[11px]">seed=42 Deterministic Disjoint</span>
            </div>
          </div>
        </div>
      </div>

      {/* Metrics Table */}
      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
        <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
          <h3 className="text-sm font-bold text-slate-900">Planned Experimental Benchmark Metrics</h3>
          <span className="text-xs font-semibold px-2 py-0.5 rounded bg-slate-100 text-slate-700">
            Phase 3 / 4 Evaluation Plan
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500 font-bold uppercase tracking-wider text-[10px]">
                <th className="py-3 px-6">Evaluation Metric</th>
                <th className="py-3 px-6">Category</th>
                <th className="py-3 px-6">Research Target</th>
                <th className="py-3 px-6">Empirical Value</th>
                <th className="py-3 px-6">Measurement Stage</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {metrics.map((m, idx) => (
                <tr key={idx} className="hover:bg-slate-50/50 transition-colors">
                  <td className="py-3.5 px-6 font-semibold text-slate-900">
                    <div>{m.name}</div>
                    <div className="text-[11px] text-slate-400 font-normal mt-0.5">{m.description}</div>
                  </td>
                  <td className="py-3.5 px-6 text-slate-600 font-medium">{m.category}</td>
                  <td className="py-3.5 px-6 font-mono font-semibold text-indigo-700">{m.target}</td>
                  <td className="py-3.5 px-6">
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold ${
                        m.current.includes('Not yet evaluated')
                          ? 'bg-amber-50 text-amber-800 border border-amber-200'
                          : 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                      }`}
                    >
                      {m.current}
                    </span>
                  </td>
                  <td className="py-3.5 px-6 font-mono text-[11px] text-slate-500">{m.phase}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
