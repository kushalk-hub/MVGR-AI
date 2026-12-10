import { useEffect, useRef, useState } from 'react'
import { BarChart3, Bell, BookOpen, ChevronDown, Clock, Database, FileText, Layers, Menu, Network, Search, Workflow, X } from 'lucide-react'
import Sidebar, { NAV, type View } from '../components/dashboard/Sidebar'
import AnalyzeText from '../components/dashboard/AnalyzeText'
import Overview from '../components/dashboard/Overview'
import History from '../components/dashboard/History'
import Report from '../components/dashboard/Report'
import GraphExplorer from '../components/dashboard/GraphExplorer'
import EvidenceExplorer from '../components/dashboard/EvidenceExplorer'
import { Embedded } from '../components/Section'
import ResearchOverview from '../components/ResearchOverview'
import DatasetExplorer from '../components/DatasetExplorer'
import ModelArchitecture from '../components/ModelArchitecture'
import ModelPerformance from '../components/ModelPerformance'
import { buildDemoRows } from '../components/dashboard/data'
import type { Result, Row } from '../components/dashboard/heuristics'
import { listAnalyses, type AnalysisDetail } from '../lib/api'

function detailToRow(detail: AnalysisDetail): Row {
  const out = detail.prediction
  const probabilities = out.probabilities ?? {}
  const positive = probabilities[out.positive_class]
  const label = out.label ?? (out.status === 'insufficient_evidence' ? 'Insufficient Evidence' : out.status === 'ok' ? 'Unknown' : 'Model unavailable')
  const model = {
    task: out.task,
    status: out.status,
    label: out.label,
    probabilities: out.probabilities,
    positiveClass: out.positive_class,
    threshold: out.fusion?.threshold ?? null,
    reason: out.reason,
    missing: out.missing_artifacts,
    timingMs: out.timing_ms,
    candidate: out.fusion?.candidate ?? null,
    probability: out.probability ?? null,
    familyProbabilities: out.family_probabilities ?? null,
    architecture: out.architecture ?? out.fusion?.candidate ?? null,
    classes: out.classes,
    graphs: out.graphs,
    graphReason: out.graph_reason,
    evidence: out.evidence,
    evidenceReason: out.evidence_reason,
    wordCount: out.word_count,
    minimumSupportedWords: out.minimum_supported_words,
  } as NonNullable<Result['model']>
  const res: Result = {
    label,
    score: positive == null ? 0 : Math.round(positive * 100),
    views: Object.entries(probabilities).map(([name, value]) => [name.replace(/_/g, ' '), Math.round(value * 100)] as [string, number]),
    hits: 0, burst: 0, hum: 0, links: 0, sentences: [], lens: [], edges: [],
    model,
  }
  const parsed = Date.parse(detail.created_at)
  return {
    id: detail.id,
    preview: detail.preview,
    text: detail.text,
    label: res.label,
    available: out.status === 'ok',
    graph: detail.graphs.length > 0,
    isDemo: false,
    res,
    ts: Number.isFinite(parsed) ? parsed : Date.now(),
  }
}

const TITLES: Partial<Record<View, [string, string, string, typeof FileText]>> = {
  analyze: ['Analyze', 'Text', 'Analyze a paragraph using the selected task’s supported classes via the backend API.', FileText],
  overview: ['Dashboard', 'Overview', 'Persisted analyses and demonstration activity summary.', FileText],
  dataset: ['Dataset', 'Explorer', 'Verified 10,000-record PADBen & BiScope corpus with strict group-disjoint task splits.', Database],
  model: ['Model', 'Performance', 'Task-specific outer-validation metrics comparing Deterministic, GNN v1/v2, and Fusion models.', BarChart3],
  arch: ['Model', 'Architecture', 'Deterministic branch (Stylometry, Writeprints, GLTR, Watermark) + two-view graph branch (Lexical & Syntactic).', Workflow],
  graph: ['Graph', 'Explorer', 'Per-analysis lexical and syntactic graphs returned by the backend, with real statistics and node inspection.', Network],
  evidence: ['Evidence', 'Explorer', 'Extracted fingerprint features, model predictions, graph-derived evidence and watermark indicators for a selected analysis.', Layers],
  docs: ['Research', 'Overview', 'Two-branch multi-view graph and deterministic feature study under connected-component validation.', BookOpen],
  history: ['Analysis', 'History', 'Persisted analyses stored by the backend, plus clearly labelled demonstration records.', Clock],
}

export default function DashboardPage() {
  const [view, setView] = useState<View>('analyze'), [rows, setRows] = useState<Row[]>(buildDemoRows), [q, setQ] = useState(''), [open, setOpen] = useState(false), [rid, setRid] = useState('')
  const [persist, setPersist] = useState<{ state: 'loading' | 'ready' | 'error'; error: string; count: number }>({ state: 'loading', error: '', count: 0 })
  const mainRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    let active = true
    listAnalyses(50, 0)
      .then((response) => {
        if (!active) return
        const stored: Row[] = response.items.map(detailToRow)
        setRows((current) => {
          const byId = new Map<string, Row>()
          stored.forEach((row: Row) => byId.set(row.id, row))
          current.forEach((row) => { if (!byId.has(row.id)) byId.set(row.id, row) })
          return [...byId.values()].sort((a, b) => b.ts - a.ts)
        })
        setPersist({ state: 'ready', error: '', count: response.total })
      })
      .catch((error) => {
        if (!active) return
        setPersist({ state: 'error', error: error instanceof Error ? error.message : String(error), count: 0 })
      })
    return () => { active = false }
  }, [])

  const filtered = rows.filter(r => (r.id + r.text).toLowerCase().includes(q.toLowerCase()))
  const scrollMainTop = () => { mainRef.current?.scrollTo(0, 0); scrollTo(0, 0) }
  const go = (v: View) => {
    if (v === 'report') setRid(rid || rows[0]?.id || '')
    if (v === 'evidence') setRid(rid || rows.find(r => r.res?.model)?.id || rows[0]?.id || '')
    setView(v); setOpen(false); scrollMainTop()
  }
  const openReport = (r: Row) => { setRid(r.id); setView('report'); scrollMainTop() }
  const add = (r: Row) => setRows(rs => [r, ...rs.filter(row => row.id !== r.id)])

  const t = TITLES[view] ?? [NAV.find(n => n[0] === view)?.[1] ?? view[0].toUpperCase() + view.slice(1), '', '', FileText] as [string, string, string, typeof FileText]
  const Icon = t[3], report = rows.find(r => r.id === rid) ?? rows[0]
  const panel = 'rounded-[28px] border border-white/80 bg-white/75 p-8 backdrop-blur-xl'
  return (
    <div className="dash-bg min-h-screen text-ink lg:h-screen lg:overflow-hidden">
      <aside className={`${open ? 'fixed inset-0 z-40 block overflow-y-auto bg-lavender p-5' : 'hidden'} lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:h-screen lg:w-[300px] lg:overflow-y-auto lg:bg-white/40 lg:p-5`}>
        <button className="mb-3 rounded-full bg-white/70 p-2 lg:hidden" onClick={() => setOpen(false)} aria-label="Close menu"><X /></button>
        <Sidebar view={view} setView={go} />
      </aside>
      <main ref={mainRef} className="min-w-0 px-4 pb-10 pt-4 sm:px-6 lg:ml-[300px] lg:h-screen lg:overflow-y-auto lg:overflow-x-hidden">
        <div className="flex items-center gap-3">
          <button className="rounded-full bg-white/70 p-2.5 lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu /></button>
          <label className="flex max-w-[780px] flex-1 items-center gap-3 rounded-full border border-white/80 bg-white/80 px-5 py-3 shadow-sm"><Search size={22} /><input value={q} onChange={e => setQ(e.target.value)} placeholder="Search analyses, reports, or nodes..." className="min-w-0 flex-1 bg-transparent text-[16px] outline-none" /></label>
          <div className="ml-auto flex items-center gap-4"><span className="relative"><Bell size={26} /><i className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-violet" /></span>
            <span className="grid h-12 w-12 place-items-center rounded-full bg-gradient-to-br from-violet to-[#6122b8] text-xl font-bold text-white">K</span><ChevronDown className="hidden sm:block" /></div>
        </div>
        {view !== 'report' && <div className="mt-5 flex items-center gap-4">
          <span className="grid h-[72px] w-[72px] shrink-0 place-items-center rounded-3xl border border-white/80 bg-white/80 text-deep shadow-md"><Icon size={38} strokeWidth={1.6} /></span>
          <div><h1 className={view === 'model' ? 'mp-page-heading' : 'text-3xl font-extrabold tracking-tight sm:text-[40px]'}>{t[0]} <span className="text-deep">{t[1]}</span></h1>{t[2] && <p className={view === 'model' ? 'mp-page-subtitle mt-1' : 'text-[17px]'}>{t[2]}</p>}</div></div>}
        {persist.state === 'loading' && <div className="mt-4 rounded-2xl border border-lilac bg-white/70 px-4 py-2 text-sm text-slate-600">Loading persisted analyses from the backend…</div>}
        {persist.state === 'error' && <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-900">Saved analyses could not be loaded: {persist.error}. The JSON API may be offline; demonstration rows remain visible and new analyses are still saved when the API is reachable.</div>}
        <div className="mt-5">
          {view === 'analyze' && <AnalyzeText count={rows.length} onAdd={add} />}
          {view === 'overview' && <Overview rows={filtered} goHistory={() => go('history')} openReport={openReport} persistedCount={persist.count} />}
          {view === 'history' && <History rows={filtered} onView={openReport} persistedCount={persist.count} />}
          {view === 'report' && report && <Report key={report.id} row={report} />}
          {view === 'graph' && <GraphExplorer rows={rows} selectedId={rid} onSelect={setRid} />}
          {view === 'evidence' && <EvidenceExplorer rows={rows} selectedId={rid} onSelect={setRid} />}
          <Embedded.Provider value={true}>
            {view === 'dataset' && <DatasetExplorer />}{view === 'model' && <ModelPerformance />}{view === 'arch' && <ModelArchitecture />}{view === 'docs' && <ResearchOverview />}
          </Embedded.Provider>
          {!['analyze', 'overview', 'history', 'report', 'dataset', 'model', 'arch', 'graph', 'evidence', 'docs'].includes(view) && <div className={panel}><h3 className="text-xl font-bold">Coming soon</h3><p className="mt-2 text-slate-500">This section isn't part of the demo yet. Try Analyze Text, Analysis History or Evidence Explorer.</p></div>}
        </div>
      </main>
    </div>
  )
}
