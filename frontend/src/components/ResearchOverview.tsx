import { motion } from 'framer-motion'
import { Boxes, Database, FileSearch, FileText, FlaskConical, Layers, Network, ShieldCheck } from 'lucide-react'
import { useContext } from 'react'
import Section, { Embedded, IconBox, Panel, PanelTitle } from './Section'
import { RESEARCH_OVERVIEW_COPY } from '../data/research'
import { GRAPH_VIEWS, HERO_VIEW_BADGES } from '../data/architecture'
import { DATASET_METADATA } from '../data/dataset'
import { TASK_ORDER, getTaskPerformance } from '../data/modelPerformance'
import './ResearchOverview.css'

const ICONS = {
  'dataset-sources': Boxes,
  'deterministic-branch': Layers,
  'graph-gnn': Network,
  'strict-fusion': ShieldCheck,
} as const

const CARD_TAGS: Record<string, { tag: string; meta: string }> = {
  'dataset-sources': {
    tag: '01 · Corpus',
    meta: '2,148 Human · 7,852 AI · 0 duplicate texts',
  },
  'deterministic-branch': {
    tag: '02 · Deterministic',
    meta: 'Stylometry 140 · Writeprints 301 · GLTR 19',
  },
  'graph-gnn': {
    tag: '03 · Graph & GNN',
    meta: '534,654 lexical · 919,678 syntactic nodes',
  },
  'strict-fusion': {
    tag: '04 · Fusion',
    meta: 'Weighted / Stack · Outer Val Only (Test: 0)',
  },
}

const floatCardClass =
  'absolute z-10 flex items-center gap-2.5 rounded-2xl border border-white/80 bg-white/85 px-3.5 py-2.5 shadow-[0_10px_28px_rgba(124,58,237,0.14)] backdrop-blur-xl transition-all duration-200 hover:-translate-y-0.5 hover:border-purple/60 hover:shadow-[0_14px_34px_rgba(124,58,237,0.20)]'

export default function ResearchOverview() {
  const emb = useContext(Embedded)
  const [lexical, syntactic, deterministic] = HERO_VIEW_BADGES
  const [lexicalSpec, syntacticSpec] = GRAPH_VIEWS

  return (
    <Section
      id="research"
      badge={RESEARCH_OVERVIEW_COPY.badge}
      title={RESEARCH_OVERVIEW_COPY.title}
      text={RESEARCH_OVERVIEW_COPY.summary}
      note={RESEARCH_OVERVIEW_COPY.protocolSummary}
    >
      <div className="ro-scope space-y-8">
        {/* 1 & 2 & 3. Hero: Research Introduction + Multi-View Graph Architecture Illustration */}
        <div className="grid items-center gap-6 lg:grid-cols-[1.06fr_0.94fr]">
          {/* Left: Research Introduction */}
          <Panel className="border-white/80 bg-white/75 p-6 shadow-[0_12px_32px_rgba(124,58,237,0.09)] sm:p-7">
            <div className="inline-flex items-center gap-2 rounded-full border border-purple/30 bg-lilac/70 px-3 py-1 text-xs font-semibold text-deep">
              <FlaskConical size={14} />
              <span>Research Introduction</span>
            </div>

            <h3 className="ro-section-heading mt-3.5 text-ink">
              Two-Branch Document Analysis Under Strict Validation
            </h3>

            <p className="ro-intro-text mt-3 text-slate-600">
              MVGR-AI investigates whether{' '}
              <span className="ro-term">two-view document graphs</span>{' '}
              (<span className="ro-term">lexical co-occurrence</span> and{' '}
              <span className="ro-term">syntactic dependency</span>) and{' '}
              <span className="ro-term">GNN v1/v2</span> add complementary signal beyond{' '}
              <span className="ro-term">deterministic stylometric, Writeprints, and GLTR features</span>{' '}
              under a <span className="ro-term">strict connected-component validation protocol</span>.
            </p>

            <p className="ro-description mt-3 text-slate-500">
              All evaluations track task-specific outer-validation performance across PADBen and BiScope cohorts with zero cross-split family or near-duplicate leakage, while keeping watermark verification strictly auxiliary.
            </p>

            <div className="mt-5 flex flex-wrap gap-2">
              <span className="rounded-full border border-lilac bg-white/80 px-3 py-1 text-xs font-medium text-ink">
                10,000 PADBen &amp; BiScope records
              </span>
              <span className="rounded-full border border-lilac bg-white/80 px-3 py-1 text-xs font-medium text-ink">
                2 Graph Views + Deterministic Branch
              </span>
              <span className="rounded-full border border-lilac bg-white/80 px-3 py-1 text-xs font-medium text-deep">
                Outer Validation Only (Test: 0)
              </span>
            </div>
          </Panel>

          {/* Right: Multi-View Graph Architecture Illustration */}
          <Panel className="border-white/80 bg-white/70 p-5 shadow-[0_12px_32px_rgba(124,58,237,0.09)] sm:p-6">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h3 className="ro-card-heading text-ink">Multi-View Graph Architecture</h3>
              <span className="ro-support-label rounded-full bg-lilac/70 px-2.5 py-0.5 text-deep">
                2 Views + Deterministic
              </span>
            </div>

            {/* Mobile (< sm): centered core + clean stacked view cards to prevent overlap */}
            <div className="mt-3 flex flex-col items-center gap-3 sm:hidden">
              <div className="flex h-20 w-20 flex-col items-center justify-center rounded-2xl bg-gradient-to-br from-purple to-deep text-white shadow-[0_14px_30px_rgba(124,58,237,0.34)]">
                <Network size={32} strokeWidth={1.8} />
                <span className="mt-0.5 text-[10px] font-semibold text-purple-100">Graph Core</span>
              </div>
              <div className="grid w-full gap-2.5">
                {[
                  { icon: Network, title: syntactic.title, sub: syntactic.subtitle, tag: 'Directed' },
                  { icon: FileText, title: lexical.title, sub: lexical.subtitle, tag: 'Window 5' },
                  { icon: Layers, title: deterministic.title, sub: deterministic.subtitle, tag: 'Features' },
                ].map(({ icon: CardIcon, title, sub, tag }) => (
                  <div key={title} className="flex items-center gap-3 rounded-2xl border border-white/80 bg-white/85 px-3.5 py-2.5 shadow-sm">
                    <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                      <CardIcon size={19} strokeWidth={1.8} />
                    </span>
                    <div className="min-w-0 flex-1 leading-tight">
                      <div className="flex items-center gap-1.5">
                        <span className="text-sm font-semibold text-ink">{title}</span>
                        <span className="rounded bg-lilac/80 px-1.5 py-0.5 text-[10px] font-medium text-deep">{tag}</span>
                      </div>
                      <span className="text-xs text-slate-500">{sub}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Tablet / Desktop (sm+): symmetrical orbit diagram */}
            <div className="relative mx-auto hidden h-[345px] w-full max-w-[490px] sm:block">
              {/* Symmetric Orbit Rings */}
              <div
                aria-hidden
                className="pointer-events-none absolute left-1/2 top-[51%] h-[264px] w-[264px] -translate-x-1/2 -translate-y-1/2 rounded-full border border-purple/35"
              />
              <div
                aria-hidden
                className="pointer-events-none absolute left-1/2 top-[51%] h-[200px] w-[200px] -translate-x-1/2 -translate-y-1/2 rounded-full border border-dashed border-purple/45"
              />

              {/* Subtle SVG Connectors from Center to 3 Stations */}
              <svg
                viewBox="0 0 490 345"
                aria-hidden
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
                <line x1="245" y1="176" x2="245" y2="54" stroke="#c084fc" strokeWidth="1.5" strokeDasharray="4 4" />
                <line x1="245" y1="176" x2="105" y2="288" stroke="#c084fc" strokeWidth="1.5" strokeDasharray="4 4" />
                <line x1="245" y1="176" x2="385" y2="288" stroke="#c084fc" strokeWidth="1.5" strokeDasharray="4 4" />
              </svg>

              {/* Central Graph Representation Core */}
              <motion.div
                animate={{ y: [0, -6, 0] }}
                transition={{ duration: 5, repeat: Infinity, ease: 'easeInOut' }}
                className="absolute left-1/2 top-[51%] z-10 flex h-28 w-28 -translate-x-1/2 -translate-y-1/2 flex-col items-center justify-center rounded-3xl bg-gradient-to-br from-purple to-deep text-white shadow-[0_18px_38px_rgba(124,58,237,0.38)]"
              >
                <Network size={40} strokeWidth={1.8} />
                <span className="mt-1 text-[10.5px] font-semibold tracking-wide text-purple-100">
                  Graph Core
                </span>
              </motion.div>

              {/* Top: Syntactic View */}
              <motion.div
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45 }}
                className={`${floatCardClass} left-1/2 top-1 -translate-x-1/2`}
              >
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                  <Network size={20} strokeWidth={1.8} />
                </span>
                <div className="min-w-0 leading-tight">
                  <div className="flex items-center gap-1.5">
                    <span className="text-sm font-semibold text-ink">{syntactic.title}</span>
                    <span className="rounded bg-lilac/80 px-1.5 py-0.5 text-[10px] font-medium text-deep">
                      Directed
                    </span>
                  </div>
                  <span className="text-xs text-slate-500">{syntactic.subtitle}</span>
                </div>
              </motion.div>

              {/* Bottom Left: Lexical View */}
              <motion.div
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, delay: 0.08 }}
                className={`${floatCardClass} bottom-1 left-1`}
              >
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                  <FileText size={20} strokeWidth={1.8} />
                </span>
                <div className="min-w-0 leading-tight">
                  <div className="flex items-center gap-1.5">
                    <span className="text-sm font-semibold text-ink">{lexical.title}</span>
                    <span className="rounded bg-lilac/80 px-1.5 py-0.5 text-[10px] font-medium text-deep">
                      Window 5
                    </span>
                  </div>
                  <span className="text-xs text-slate-500">{lexical.subtitle}</span>
                </div>
              </motion.div>

              {/* Bottom Right: Deterministic Branch */}
              <motion.div
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, delay: 0.16 }}
                className={`${floatCardClass} bottom-1 right-1`}
              >
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                  <Layers size={20} strokeWidth={1.8} />
                </span>
                <div className="min-w-0 leading-tight">
                  <span className="block text-sm font-semibold text-ink">{deterministic.title}</span>
                  <span className="block text-xs text-slate-500">{deterministic.subtitle}</span>
                </div>
              </motion.div>
            </div>
          </Panel>
        </div>

        {/* 4. Research Methodology & Protocol */}
        <section aria-labelledby="ro-methodology-heading">
          <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
            <div>
              <h3 id="ro-methodology-heading" className="ro-section-heading text-ink">
                Research Methodology &amp; Protocol
              </h3>
              <p className="ro-description mt-1 text-slate-500">
                Four complementary stages from leakage-audited data construction to task-specific OOF probability fusion.
              </p>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {RESEARCH_OVERVIEW_COPY.contributions.map(({ id, title, detail }) => {
              const I = ICONS[id as keyof typeof ICONS] ?? FlaskConical
              const metaInfo = CARD_TAGS[id]
              return (
                <motion.div key={id} whileHover={{ y: -4 }} transition={{ duration: 0.2 }} className="h-full">
                  <Panel className="flex h-full flex-col justify-between border-white/80 bg-white/75 p-5 shadow-[0_10px_28px_rgba(124,58,237,0.08)] transition-all duration-200 hover:border-purple/50 hover:shadow-[0_16px_36px_rgba(124,58,237,0.14)] sm:p-6">
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="grid h-11 w-11 shrink-0 place-items-center rounded-2xl bg-lilac/85 text-violet">
                          <I size={24} strokeWidth={1.8} />
                        </span>
                        {metaInfo && (
                          <span className="rounded-full bg-lilac/65 px-2.5 py-0.5 text-xs font-medium text-deep">
                            {metaInfo.tag}
                          </span>
                        )}
                      </div>

                      <h4 className="ro-card-heading mt-4 text-ink">{title}</h4>
                      <p className="ro-description mt-2 text-slate-600">{detail}</p>
                    </div>

                    {metaInfo && (
                      <p className="ro-support-label mt-4 border-t border-lilac/60 pt-3 text-slate-500">
                        {metaInfo.meta}
                      </p>
                    )}
                  </Panel>
                </motion.div>
              )
            })}
          </div>
        </section>

        {/* 5. Dataset & Validation Summary */}
        <section aria-labelledby="ro-summary-heading">
          <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
            <div>
              <h3 id="ro-summary-heading" className="ro-section-heading text-ink">
                Dataset &amp; Validation Summary
              </h3>
              <p className="ro-description mt-1 text-slate-500">
                Recorded corpus scale and task-wise outer-validation macro-F1 scores ({DATASET_METADATA.fileName}, SHA-256{' '}
                <span className="ro-mono text-ink">{DATASET_METADATA.sha256Short}</span>).
              </p>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-[0.95fr_1.05fr]">
            {/* Corpus & Graph Representation Stats */}
            <Panel className="border-white/80 bg-white/75 p-5 shadow-[0_10px_28px_rgba(124,58,237,0.08)] sm:p-6">
              <div className="flex items-center gap-2.5">
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                  <Database size={19} strokeWidth={1.8} />
                </span>
                <h4 className="ro-card-heading text-ink">Corpus &amp; Two-View Graph Scale</h4>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3">
                <div className="rounded-2xl border border-lilac/70 bg-white/75 p-3.5">
                  <p className="ro-support-label text-slate-500">Total Records</p>
                  <p className="ro-mono mt-1 text-xl font-bold text-ink">
                    {DATASET_METADATA.totalRecords.toLocaleString()}
                  </p>
                  <p className="ro-support-label mt-0.5 text-slate-500">
                    PADBen 7,157 · BiScope 2,843
                  </p>
                </div>

                <div className="rounded-2xl border border-lilac/70 bg-white/75 p-3.5">
                  <p className="ro-support-label text-slate-500">Authorship Split</p>
                  <p className="ro-mono mt-1 text-xl font-bold text-ink">
                    2,148 / 7,852
                  </p>
                  <p className="ro-support-label mt-0.5 text-slate-500">
                    Human (21.5%) · AI (78.5%)
                  </p>
                </div>

                <div className="rounded-2xl border border-lilac/70 bg-white/75 p-3.5">
                  <p className="ro-support-label text-slate-500">{lexicalSpec.title}</p>
                  <p className="ro-mono mt-1 text-base font-bold text-ink">
                    {lexicalSpec.corpusNodes.toLocaleString()} nodes
                  </p>
                  <p className="ro-support-label mt-0.5 text-slate-500">
                    {lexicalSpec.corpusEdges.toLocaleString()} edges
                  </p>
                </div>

                <div className="rounded-2xl border border-lilac/70 bg-white/75 p-3.5">
                  <p className="ro-support-label text-slate-500">{syntacticSpec.title}</p>
                  <p className="ro-mono mt-1 text-base font-bold text-ink">
                    {syntacticSpec.corpusNodes.toLocaleString()} nodes
                  </p>
                  <p className="ro-support-label mt-0.5 text-slate-500">
                    {syntacticSpec.corpusEdges.toLocaleString()} edges
                  </p>
                </div>
              </div>
            </Panel>

            {/* Task-Wise Outer Validation Summary */}
            <Panel className="border-white/80 bg-white/75 p-5 shadow-[0_10px_28px_rgba(124,58,237,0.08)] sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lilac/85 text-violet">
                    <ShieldCheck size={19} strokeWidth={1.8} />
                  </span>
                  <h4 className="ro-card-heading text-ink">Task-Wise Outer Validation</h4>
                </div>
                <span className="ro-support-label rounded-full bg-lilac/70 px-2.5 py-0.5 text-deep">
                  Test Set: 0
                </span>
              </div>

              <div className="mt-4 overflow-x-auto rounded-2xl border border-lilac/70 bg-white/65">
                <table className="w-full min-w-[440px] text-left">
                  <thead>
                    <tr className="border-b border-lilac bg-lilac/50 text-xs font-semibold uppercase tracking-wide text-ink">
                      <th className="px-3.5 py-2.5">Task</th>
                      <th className="px-3 py-2.5">Selected Fusion</th>
                      <th className="px-3 py-2.5 text-right">Val n</th>
                      <th className="px-3.5 py-2.5 text-right">Macro-F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-lilac/60 text-sm text-slate-700">
                    {TASK_ORDER.map(taskId => {
                      const perf = getTaskPerformance(taskId)
                      return (
                        <tr key={taskId} className="hover:bg-lilac/20">
                          <td className="px-3.5 py-2.5 font-medium text-ink">{perf.shortLabel}</td>
                          <td className="px-3 py-2.5 text-[13px] text-slate-600">{perf.selectedModel}</td>
                          <td className="ro-mono px-3 py-2.5 text-right text-[13px]">
                            {perf.nValidation}
                          </td>
                          <td className="ro-mono px-3.5 py-2.5 text-right text-[13.5px] font-semibold text-deep">
                            {perf.selectedMetrics.macroF1.toFixed(4)}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              <p className="ro-support-label mt-3 text-slate-500">
                Note: Task 5 contains 39 Class-0 vs 664 Class-1 validation samples; results are cohort-specific outer validation only.
              </p>
            </Panel>
          </div>
        </section>

        {!emb && <div className="hidden" aria-hidden />}
      </div>
      <span className="hidden"><IconBox><FileSearch /></IconBox><PanelTitle>.</PanelTitle></span>
    </Section>
  )
}
