import { useState } from 'react'
import { BarChart3, Bell, BookOpen, ChevronDown, Clock, Database, FileText, Menu, Network, Search, Workflow, X } from 'lucide-react'
import Sidebar, { NAV, type View } from '../components/dashboard/Sidebar'
import AnalyzeText from '../components/dashboard/AnalyzeText'
import Overview from '../components/dashboard/Overview'
import History from '../components/dashboard/History'
import Report from '../components/dashboard/Report'
import { Embedded } from '../components/Section'
import ResearchOverview from '../components/ResearchOverview'
import DatasetExplorer from '../components/DatasetExplorer'
import ModelArchitecture from '../components/ModelArchitecture'
import ModelPerformance from '../components/ModelPerformance'
import AnalysisOutput from '../components/AnalysisOutput'
import { buildDemoRows } from '../components/dashboard/data'
import type { Row } from '../components/dashboard/heuristics'

const TITLES: Partial<Record<View, [string, string, string, typeof FileText]>> = {
  analyze: ['Analyze', 'Text', 'Analyze a paragraph of text and detect whether it is AI-generated, human-written, or paraphrased.', FileText],
  overview: ['Dashboard', 'Overview', 'A summary of recent analyses and platform activity.', FileText],
  dataset: ['Dataset', 'Explorer', 'A diverse and balanced dataset for studying AI-generated, human-written and paraphrased text.', Database],
  model: ['Model', 'Performance', 'Comprehensive evaluation results on the multi-view graph learning model.', BarChart3],
  arch: ['Model', 'Architecture', 'How semantic, structural and lexical views are built from text and learned as unified representations.', Workflow],
  graph: ['Graph', 'Explorer', 'From text to explainable evidence: classification, graph insights, fingerprint similarity and watermark detection.', Network],
  docs: ['Research', 'Overview', 'Understanding text beyond words with multi-view graph representation learning.', BookOpen],
  history: ['Analysis', 'History', 'Review and revisit previous text analysis reports.', Clock],
}

export default function DashboardPage() {
  const [view, setView] = useState<View>('analyze'), [rows, setRows] = useState<Row[]>(buildDemoRows), [q, setQ] = useState(''), [open, setOpen] = useState(false), [rid, setRid] = useState('')
  const filtered = rows.filter(r => (r.id + r.text).toLowerCase().includes(q.toLowerCase()))
  const go = (v: View) => { if (v === 'evidence') { setRid(rid || rows[0]?.id || ''); v = 'report' } setView(v); setOpen(false); scrollTo(0, 0) }
  const openReport = (r: Row) => { setRid(r.id); setView('report'); scrollTo(0, 0) }
  const add = (r: Row) => setRows(rs => [{ ...r, ts: Math.max(r.ts, (rs[0]?.ts ?? 0) + 60000) }, ...rs])
  const t = TITLES[view] ?? [NAV.find(n => n[0] === view)?.[1] ?? view[0].toUpperCase() + view.slice(1), '', '', FileText] as [string, string, string, typeof FileText]
  const Icon = t[3], report = rows.find(r => r.id === rid) ?? rows[0]
  const panel = 'rounded-[28px] border border-white/80 bg-white/75 p-8 backdrop-blur-xl'
  return (
    <div className="dash-bg min-h-screen text-ink lg:grid lg:grid-cols-[300px_1fr]">
      <aside className={`${open ? 'fixed inset-0 z-40 block overflow-auto bg-lavender p-5' : 'hidden'} lg:sticky lg:top-0 lg:block lg:h-screen lg:overflow-auto lg:bg-white/40 lg:p-5`}>
        <button className="mb-3 rounded-full bg-white/70 p-2 lg:hidden" onClick={() => setOpen(false)} aria-label="Close menu"><X /></button>
        <Sidebar view={view} setView={go} />
      </aside>
      <main className="min-w-0 px-4 pb-10 pt-4 sm:px-6">
        <div className="flex items-center gap-3">
          <button className="rounded-full bg-white/70 p-2.5 lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu /></button>
          <label className="flex max-w-[780px] flex-1 items-center gap-3 rounded-full border border-white/80 bg-white/80 px-5 py-3 shadow-sm"><Search size={22} /><input value={q} onChange={e => setQ(e.target.value)} placeholder="Search analyses, reports, or nodes..." className="min-w-0 flex-1 bg-transparent text-[16px] outline-none" /></label>
          <div className="ml-auto flex items-center gap-4"><span className="relative"><Bell size={26} /><i className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-violet" /></span>
            <span className="grid h-12 w-12 place-items-center rounded-full bg-gradient-to-br from-violet to-[#6122b8] text-xl font-bold text-white">K</span><ChevronDown className="hidden sm:block" /></div>
        </div>
        {view !== 'report' && <div className="mt-5 flex items-center gap-4">
          <span className="grid h-[72px] w-[72px] shrink-0 place-items-center rounded-3xl border border-white/80 bg-white/80 text-deep shadow-md"><Icon size={38} strokeWidth={1.6} /></span>
          <div><h1 className="text-3xl font-extrabold tracking-tight sm:text-[40px]">{t[0]} <span className="text-deep">{t[1]}</span></h1>{t[2] && <p className="text-[17px]">{t[2]}</p>}</div></div>}
        <div className="mt-5">
          {view === 'analyze' && <AnalyzeText count={rows.length} onAdd={add} />}
          {view === 'overview' && <Overview rows={filtered} goHistory={() => go('history')} openReport={openReport} />}
          {view === 'history' && <History rows={filtered} onView={openReport} />}
          {view === 'report' && report && <Report key={report.id} row={report} />}
          <Embedded.Provider value={true}>
            {view === 'dataset' && <DatasetExplorer />}{view === 'model' && <ModelPerformance />}{view === 'arch' && <ModelArchitecture />}{view === 'graph' && <AnalysisOutput />}{view === 'docs' && <ResearchOverview />}
          </Embedded.Provider>
          {!['analyze', 'overview', 'history', 'report', 'dataset', 'model', 'arch', 'graph', 'docs'].includes(view) && <div className={panel}><h3 className="text-xl font-bold">Coming soon</h3><p className="mt-2 text-slate-500">This section isn't part of the demo yet. Try Analyze Text, Analysis History or Evidence Explorer.</p></div>}
        </div>
      </main>
    </div>
  )
}
