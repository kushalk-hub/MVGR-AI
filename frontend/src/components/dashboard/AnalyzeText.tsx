import { useEffect, useState } from 'react'
import { ArrowLeftRight, BookOpen, Check, ChevronDown, Info, Network, PlayCircle, SlidersHorizontal, Sparkles, Target, Trash2, ArrowRight, AlertTriangle } from 'lucide-react'
import { SAMPLES, compareTexts, rowFromAnalysis, type Result, type Row } from './heuristics'
import { createAnalysis, fetchHealth, fetchModels, type ApiHealthResponse, type TaskName } from '../../lib/api'
import { TASK_CLASSES, TASKS } from '../../data/research'
import GraphExplorer from './GraphExplorer'
import FingerprintWatermark from './FingerprintWatermark'

const card = 'rounded-[28px] border border-white/80 bg-white/70 shadow-[0_12px_36px_rgba(147,51,234,.10)] backdrop-blur-xl'
const OPTS = [['source', 'Source Detection', 'Interpret only within the selected task classes'], ['para', 'Paraphrase Detection', 'Available only where the selected task distinguishes paraphrase classes'], ['graph', 'Graph Evidence', 'Shows configured graph views returned with the prediction']] as const
const EXAMPLES = ['“AI-style formal transition example (demo input)…”', '“Colloquial narrative example (demo input)…”', '“Paraphrased prose example (demo input)…”']

function Select({ icon, value, onChange, options, disabled }: { icon: React.ReactNode; value: string; onChange: (v: string) => void; options: [string, string][]; disabled?: boolean }) {
  return (
    <div className="relative"><span className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-deep">{icon}</span>
      <select value={value} onChange={e => onChange(e.target.value)} disabled={disabled} className="w-full appearance-none rounded-2xl border border-lilac bg-white/90 py-3.5 pl-12 pr-10 text-[17px] font-semibold outline-none focus:border-purple disabled:opacity-70">{options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
      <ChevronDown className="pointer-events-none absolute right-4 top-1/2 -translate-y-1/2" size={20} /></div>)
}

function ModelResult({ row }: { row: Row }) {
  const m = row.res?.model
  if (!m) return null
  const probabilities = m.probabilities ? Object.entries(m.probabilities) : []
  const fused = m.probability ?? null
  const families = m.familyProbabilities ? Object.entries(m.familyProbabilities) : []
  const architecture = m.architecture ?? m.candidate ?? null
  return (
    <div className={`${card} p-6`}>
      <h3 className="mb-2 text-xl font-bold">Result</h3>
      <p className={`text-3xl font-extrabold ${m.status === 'ok' ? '' : 'text-[#d4234f]'}`}>{m.status === 'ok' ? m.label : m.status === 'insufficient_evidence' ? 'Insufficient Evidence' : 'Model unavailable'}</p>
      <p className="mt-1 text-slate-500">Task: {m.task}{architecture ? ` · Architecture: ${architecture}` : ''}{m.candidate ? ` · Fusion: ${m.candidate}` : ''}{m.timingMs != null ? ` · ${m.timingMs.toFixed(1)} ms` : ''}</p>
      {fused != null && <p className="mt-2 text-[17px]"><span className="font-semibold">Fused probability: </span><b>{(fused * 100).toFixed(2)}%</b></p>}
      {families.length > 0 && <div className="mt-4 space-y-3">
        <p className="text-sm font-bold text-slate-600">Family probabilities</p>
        {families.map(([name, value]) => <div key={name} className="text-[15px]"><div className="flex justify-between gap-3"><span className="capitalize">{name.replace(/_/g, ' ')}</span><b>{(value * 100).toFixed(1)}%</b></div><div className="mt-1.5 h-2.5 overflow-hidden rounded-full bg-lilac"><div className="h-full rounded-full bg-gradient-to-r from-purple to-violet" style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div></div>)}
      </div>}
      {m.classes.length > 0 && <p className="mt-4 text-sm text-slate-600">This task supports: <b>{m.classes.join(' · ')}</b></p>}
      {m.task === 'biscope_ai_only' && <p className="mt-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">BiScope classifies AI-original vs AI-paraphrased text. It has no human-text class and cannot identify human-written text.</p>}
      {probabilities.length > 0 && <div className="mt-4 space-y-3">
        {probabilities.map(([name, value]) => <div key={name} className="text-[15px]"><div className="flex justify-between gap-3"><span className="capitalize">{name.replace(/_/g, ' ')}</span><b>{(value * 100).toFixed(1)}%</b></div><div className="mt-1.5 h-2.5 overflow-hidden rounded-full bg-lilac"><div className="h-full rounded-full bg-gradient-to-r from-purple to-violet" style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div></div>)}
        {m.threshold != null && <p className="text-sm text-slate-500">Decision threshold: {m.threshold}</p>}
      </div>}
      {m.status === 'insufficient_evidence' && <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-amber-950">
        <p className="font-bold">This text is too short for a reliable Task 2 classification.</p>
        <p className="mt-1 text-sm">No human or AI label was assigned. This text has {m.wordCount ?? 'an unknown number of'} words; at least {m.minimumSupportedWords ?? 16} are required by the experimental policy.</p>
      </div>}
      {m.status !== 'ok' && m.status !== 'insufficient_evidence' && <>
        <p className="mt-4 text-sm text-slate-600">{m.reason}</p>
        {m.missing.length > 0 && <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50/80 p-4">
          <p className="flex items-center gap-2 font-bold text-amber-800"><AlertTriangle size={20} />Missing or incompatible artifacts</p>
          <ul className="mt-2 space-y-1 text-sm text-amber-900">{m.missing.map(name => <li key={name} className="break-all">• {name}</li>)}</ul>
        </div>}
      </>}
      <p className="mt-4 text-xs italic text-slate-500">Real backend response. No browser heuristics and no fabricated probabilities.</p>
    </div>
  )
}

export default function AnalyzeText({ onAdd, count }: { onAdd: (r: Row) => void; count: number }) {
  const [tab, setTab] = useState<'single' | 'compare'>('single')
  const [text, setText] = useState(''), [a, setA] = useState(''), [b, setB] = useState('')
  const [model] = useState('multi'), [focus, setFocus] = useState<TaskName>('task2')
  const [taskClasses, setTaskClasses] = useState(TASK_CLASSES)
  const [opts, setOpts] = useState({ source: true, para: true, graph: true })
  const [res, setRes] = useState<Result | null>(null), [err, setErr] = useState(''), [sim, setSim] = useState<number | null>(null), [busy, setBusy] = useState(false)
  const [health, setHealth] = useState<{ state: 'checking' | 'connected' | 'degraded' | 'offline'; detail: string }>({ state: 'checking', detail: 'Checking backend inference API…' })
  const wc = (text.trim().match(/\S+/g) || []).length

  useEffect(() => {
    let active = true
    fetchHealth().then((info: ApiHealthResponse) => {
      if (!active) return
      setHealth({
        state: info.model_available ? 'connected' : 'degraded',
        detail: info.reason,
      })
    }).catch(() => {
      if (!active) return
      setHealth({
        state: 'offline',
        detail: 'Inference API is not connected. Start the FastAPI backend to run trained-model predictions; no synthetic scores are generated.',
      })
    })
    fetchModels().then(response => {
      if (!active) return
      setTaskClasses(current => {
        const next = { ...current }
        for (const task of response.tasks) next[task.task] = task.classes
        return next
      })
    }).catch(() => undefined)
    return () => { active = false }
  }, [])

  const run = async () => {
    if (tab === 'compare') { setSim(compareTexts(a, b)); return }
    if (!text.trim()) { setErr('Please enter text to analyze.'); setRes(null); return }
    setErr(''); setBusy(true)
    try {
      // The backend runs the prediction once and persists the analysis before
      // returning. If persistence fails the request fails, so the UI never shows
      // an analysis that was not actually saved.
      const detail = await createAnalysis(text, focus, model)
      const row = rowFromAnalysis(detail)
      setRes(row.res ?? null)
      onAdd(row)
    } catch (e) {
      setRes(null)
      setErr(e instanceof Error ? `${e.message} No analysis was saved and no demo fallback was used.` : 'The analysis request failed. No analysis was saved and no demo fallback was used.')
    } finally {
      setBusy(false)
    }
  }
  const clear = () => { setText(''); setA(''); setB(''); setRes(null); setSim(null); setErr('') }

  return (
    <>
      <div className="grid gap-5 xl:grid-cols-[1.55fr_1fr]">
        <div className={`${card} p-6`}>
          <div className="grid grid-cols-2 rounded-2xl bg-lilac/50 p-0 text-[18px] font-semibold">
            {([['single', 'Single Text Analysis', Sparkles], ['compare', 'Compare Texts', ArrowLeftRight]] as const).map(([k, l, I]) => (
              <button key={k} onClick={() => setTab(k)} className={`flex items-center justify-center gap-2.5 rounded-2xl py-3.5 transition ${tab === k ? 'bg-gradient-to-r from-deep to-violet text-white shadow-lg shadow-violet/30' : ''}`}><I size={22} />{l}</button>))}
          </div>
          {tab === 'single' ? (<>
            <div className="mt-6 flex flex-wrap items-center justify-between gap-2"><h3 className="text-xl font-bold">Input Text (Paragraph)</h3><span className="text-[15px]">Word Count: {wc} <i className="mx-1 text-slate-300">|</i> Character Count: {text.length}</span></div>
            <textarea value={text} onChange={e => setText(e.target.value)} placeholder="Paste or type your paragraph here..." className="mt-3 h-64 w-full resize-y rounded-2xl border border-lilac bg-white/90 p-4 text-[17px] outline-none placeholder:text-purple focus:border-purple" />
          </>) : (<div className="mt-6 grid gap-4 md:grid-cols-2">{[['Text A', a, setA], ['Text B', b, setB]].map(([l, v, f]: any) => <div key={l}><h3 className="mb-2 text-lg font-bold">{l}</h3><textarea value={v} onChange={e => f(e.target.value)} placeholder="Paste text here..." className="h-60 w-full resize-y rounded-2xl border border-lilac bg-white/90 p-4 outline-none placeholder:text-purple focus:border-purple" /></div>)}</div>)}
          {tab === 'single' && <div className="mt-6 grid gap-5 sm:grid-cols-2">
            <div><p className="mb-2 px-1 font-bold">Analysis Model</p><Select icon={<Network size={20} />} value={model} onChange={() => undefined} options={[['multi', 'MVGR-AI (Multi-View)']]} disabled /><p className="mt-1.5 px-1 text-xs text-slate-500">Fusion always uses deterministic + lexical/syntactic views.</p><p className={`mt-2 rounded-xl px-3 py-2 text-xs font-medium ${health.state === 'connected' ? 'bg-emerald-50 text-emerald-800' : health.state === 'checking' ? 'bg-lilac/40 text-slate-600' : 'bg-amber-50 text-amber-900'}`}>{health.detail}</p></div>
            <div><p className="mb-2 px-1 font-bold">Analysis Focus</p><Select icon={<Target size={20} />} value={focus} onChange={v => setFocus(v as TaskName)} options={TASKS} /><p className="mt-1.5 px-1 text-xs text-slate-500">Task selection is sent to the backend prediction endpoint.</p><p className="mt-2 rounded-xl bg-lilac/50 p-3 text-sm">Supported classes: <b>{(res?.model?.task === focus ? res.model.classes : taskClasses[focus]).join(' · ')}</b></p>{focus === 'biscope_ai_only' && <p className="mt-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">BiScope is an AI-original vs AI-paraphrased task. It cannot identify human text; its predictions must not be interpreted as human-vs-AI results.</p>}</div></div>}
          {err && <p className="mt-3 font-semibold text-[#d4234f]">{err}</p>}
          <div className="mt-6 flex flex-wrap justify-center gap-4">
            <button onClick={clear} className="flex w-48 items-center justify-center gap-2.5 rounded-full border border-lilac bg-white/90 py-3.5 text-lg font-semibold shadow-sm hover:-translate-y-0.5"><Trash2 size={22} />Clear</button>
            <button onClick={run} disabled={busy} className="flex min-w-[260px] flex-1 items-center justify-center gap-2.5 rounded-full bg-gradient-to-b from-deep to-[#6d28d9] py-3.5 text-lg font-semibold text-white shadow-xl shadow-violet/30 hover:-translate-y-0.5 disabled:cursor-not-allowed disabled:opacity-70 sm:max-w-[430px]"><PlayCircle size={24} fill="white" stroke="#7C3AED" />{tab === 'single' ? (busy ? 'Analyzing…' : 'Analyze Text') : 'Compare Texts'}</button>
          </div>
        </div>
        <div className="space-y-5">
          <div className={`${card} p-5`}><h3 className="mb-3 flex items-center gap-3 text-2xl font-bold"><SlidersHorizontal className="text-violet" />Analysis Options</h3>
            {OPTS.map(([k, t, d]) => (<label key={k} className="flex cursor-pointer items-center gap-4 py-2.5">
              <input type="checkbox" className="peer sr-only" checked={opts[k]} onChange={() => setOpts({ ...opts, [k]: !opts[k] })} />
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-md border-2 border-violet text-white peer-checked:bg-violet [&>svg]:opacity-0 peer-checked:[&>svg]:opacity-100"><Check size={20} strokeWidth={3} /></span>
              <span className="flex-1"><b className="block text-[18px] leading-tight">{t}</b><span className="text-[15px] text-slate-500">{d}</span></span><Info size={22} className="text-violet" /></label>))}</div>
          <div className={`${card} p-5`}><h3 className="mb-3 flex items-center gap-3 text-2xl font-bold"><BookOpen className="text-violet" />Quick Examples</h3>
            <div className="space-y-3">{EXAMPLES.map((e, i) => <button key={e} onClick={() => { setTab('single'); setText(SAMPLES[i]) }} className="flex w-full items-center justify-between rounded-2xl border border-lilac bg-white/90 px-5 py-3.5 text-left text-[17px] shadow-sm transition hover:-translate-y-0.5">{e}<ArrowRight size={20} className="text-violet" /></button>)}</div></div>
        </div>
      </div>
      {sim !== null && tab === 'compare' && <div className={`${card} mt-5 p-6`}><h3 className="text-xl font-bold">Vocabulary overlap: {sim}%</h3><div className="mt-3 h-2.5 rounded-full bg-lilac"><div className="h-full rounded-full bg-gradient-to-r from-purple to-violet" style={{ width: `${sim}%` }} /></div><p className="mt-3 text-sm italic text-slate-500">Demo only: word-overlap (Jaccard) of content words, not the trained model.</p></div>}
      {res && tab === 'single' && <div className="mt-5 space-y-5">
        <div className="grid gap-5 lg:grid-cols-[1fr_1.2fr]">
          <ModelResult row={{ id: '', preview: '', text, label: res.label, available: res.model?.status === 'ok', graph: false, ts: Date.now(), res }} />
          {opts.graph && <div className={`${card} p-6`}>
            <h3 className="mb-3 flex items-center gap-2 text-xl font-bold"><Network className="text-violet" />Graph evidence</h3>
            <GraphExplorer compact rows={[{ id: 'AN-current', preview: text.slice(0, 38) + '…', text, label: res.label, available: res.model?.status === 'ok', graph: Boolean(res.model?.graphs?.length), isDemo: false, res, ts: Date.now() }]} />
          </div>}
        </div>
        <FingerprintWatermark evidence={res.model?.evidence ?? null} reason={res.model?.evidenceReason} />
      </div>}
    </>
  )
}
