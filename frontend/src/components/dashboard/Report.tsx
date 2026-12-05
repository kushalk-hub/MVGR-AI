import { useMemo, useState } from 'react'
import { AlertTriangle, Ban, Bot, CheckCircle2, ChevronDown, Download, FileText, Fingerprint, Network, Share2, Shield, XCircle } from 'lucide-react'
import { analyzeText, type Row } from './heuristics'
import { fmtLong } from './data'
import SentenceGraph from './SentenceGraph'

const TABS = ['Overview', 'Classification', 'Graph Analysis', 'Fingerprint', 'Watermark']
const panel = 'rounded-[26px] border border-white/80 bg-white/75 shadow-[0_10px_30px_rgba(147,51,234,.10)] backdrop-blur-xl'
const LIMITS = ['Classification may be unreliable for some inputs.', 'Watermark detection is text-oriented and assumes a clear proof of human authorship.', 'Fingerprint similarity indicates a resemblance to a reference, not authorship.', 'Graph evidence depends on the input and graph construction.']

function Card({ title, ok, status, icon, pill, tone }: { title: string; ok: boolean | null; status: string; icon: React.ReactNode; pill: string; tone: string }) {
  return (<div className={`${panel} p-4`}><h4 className="text-[22px] font-bold">{title}</h4>
    <p className={`mt-1 flex items-center gap-2 text-[22px] font-bold ${ok === null ? 'text-deep' : ok ? 'text-[#12823f]' : 'text-[#d4234f]'}`}>{ok === null ? <Ban size={26} /> : ok ? <CheckCircle2 size={28} fill="#16a34a" stroke="#fff" /> : <XCircle size={28} fill="#e11d48" stroke="#fff" />}{status}</p>
    <div className={`mt-3 flex items-center justify-center gap-2.5 rounded-2xl py-2.5 text-[18px] font-bold ${tone}`}>{icon}{pill}</div></div>)
}

export default function Report({ row }: { row: Row }) {
  const [tab, setTab] = useState(0), [open, setOpen] = useState(true), [note, setNote] = useState('')
  const graphRes = useMemo(() => analyzeText(row.text, 'multi', 'auto'), [row])
  const flash = (m: string) => { setNote(m); setTimeout(() => setNote(''), 2200) }
  const download = () => {
    const body = `MVGR-AI Analysis Report${row.res?.model ? '' : ' (demo)'}\nAnalysis ID: ${row.id}\nCompleted: ${fmtLong(row.ts)}\nClassification: ${row.available ? row.label : 'Unavailable'}\nGraph analysis: ${row.graph ? 'Available (3 views)' : 'Unavailable'}\nWatermark: not evaluated\n\nInput text:\n${row.text}\n`
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([body], { type: 'text/plain' })), download: `${row.id}-report.txt` }); a.click(); URL.revokeObjectURL(a.href)
  }
  const share = async () => { try { await navigator.clipboard.writeText(location.href); flash('Link copied') } catch { flash('Copy not available') } }
  return (
    <>
      <div className="flex flex-wrap items-center gap-4">
        <span className="grid h-[72px] w-[72px] shrink-0 place-items-center rounded-3xl border border-white/80 bg-white/80 text-deep shadow-md"><FileText size={38} strokeWidth={1.6} /></span>
        <div className="min-w-0 flex-1"><h1 className="text-3xl font-extrabold tracking-tight sm:text-[40px]">Analysis Report</h1>
          <p className="text-[17px]">Analysis ID: <b>{row.id}</b> <i className="mx-2 not-italic text-slate-400">|</i> Completed: {fmtLong(row.ts)}</p></div>
        <div className="flex gap-3"><button onClick={download} className="flex items-center gap-2.5 rounded-full bg-gradient-to-b from-deep to-[#5b21b6] px-6 py-3.5 text-[17px] font-bold text-white shadow-lg shadow-violet/30"><Download size={22} />Download Report</button>
          <button onClick={share} className="flex items-center gap-2.5 rounded-full border border-lilac bg-white/90 px-7 py-3.5 text-[17px] font-bold shadow-sm"><Share2 size={22} />{note || 'Share'}</button></div>
      </div>
      <div className="mt-6 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">{TABS.map((t, i) => <button key={t} onClick={() => setTab(i)} className={`rounded-2xl border py-3.5 text-[18px] font-semibold transition ${tab === i ? 'border-transparent bg-gradient-to-b from-deep to-[#5b21b6] text-white shadow-lg shadow-violet/30' : 'border-lilac bg-white/70 hover:bg-white'}`}>{t}</button>)}</div>
      {tab === 0 && <>
        <h2 className="mb-4 mt-7 text-3xl font-extrabold tracking-tight">Analysis Summary</h2>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Card title="Classification" ok={row.available} status={row.available ? 'Available' : 'Unavailable'} icon={<Bot size={26} className="text-deep" />} pill={row.available ? row.label : 'No result'} tone="bg-lilac/70 text-deep" />
          <Card title="Graph Analysis" ok={row.graph} status={row.graph ? 'Available' : 'Unavailable'} icon={<Network size={26} className="text-deep" />} pill={row.graph ? '3 Views' : 'No graph'} tone="bg-[#dbeafe] text-[#1e3a8a]" />
          <Card title="Fingerprint" ok={null} status="Not evaluated" icon={<Fingerprint size={26} className="text-slate-500" />} pill="No evidence" tone="bg-lilac/50 text-slate-600" />
          <Card title="Watermark" ok={null} status="Not Detected" icon={<Shield size={24} className="text-slate-500" />} pill="No evidence" tone="bg-lilac/50 text-slate-600" />
        </div>
        <div className={`${panel} mt-4 p-5`}><h3 className="text-[26px] font-bold">Input Text (Preview)</h3><div className="mt-2 flex gap-4"><FileText size={30} className="mt-1 shrink-0 text-violet" /><p className="text-[18px] leading-snug">{row.text.length > 190 ? row.text.slice(0, 190).trimEnd() + '…' : row.text}</p></div></div>
      </>}
      {tab === 1 && <div className={`${panel} mt-6 p-6`}><h3 className="text-2xl font-bold">Classification</h3>
        <p className="mt-3 text-3xl font-extrabold">{row.available ? row.label : 'Unavailable'}</p>
        {row.res?.model ? <>
          {row.res.model.probabilities && row.res.views.map(([l, v]) => <div key={l} className="mt-4 max-w-xl text-[15px]"><div className="flex justify-between gap-3"><span className="capitalize">{l}</span><b>{v}%</b></div><div className="mt-1.5 h-2.5 overflow-hidden rounded-full bg-lilac"><div className="h-full rounded-full bg-gradient-to-r from-purple to-violet" style={{ width: `${v}%` }} /></div></div>)}
          <p className="mt-4 text-sm text-slate-600">{row.res.model.reason}</p>
          {row.res.model.missing.length > 0 && <div className="mt-3 rounded-2xl border border-amber-200 bg-amber-50/80 p-4"><p className="font-bold text-amber-800">Missing or incompatible artifacts</p><ul className="mt-1 space-y-1 text-sm text-amber-900">{row.res.model.missing.map(name => <li key={name} className="break-all">• {name}</li>)}</ul></div>}
          <p className="mt-4 text-sm italic text-slate-500">Real backend response. No demo heuristics and no fabricated probabilities.</p>
        </> : row.res ? <>{row.res.views.map(([l, v]) => <div key={l} className="mt-4 max-w-xl text-[15px]"><div className="flex justify-between"><span>{l}</span><b>{v}%</b></div><div className="mt-1.5 h-2.5 overflow-hidden rounded-full bg-lilac"><div className="h-full rounded-full bg-gradient-to-r from-purple to-violet" style={{ width: `${v}%` }} /></div></div>)}<p className="mt-4 text-sm italic text-slate-500">Demo heuristics from this browser session, not the trained model.</p></> : <p className="mt-3 text-slate-500">Detailed view scores aren't stored for this sample record. This is demo data.</p>}</div>}
      {tab === 2 && <div className={`${panel} mt-6 p-6`}><h3 className="mb-2 flex items-center gap-2 text-2xl font-bold"><Network className="text-violet" />Graph Analysis</h3>
        {graphRes ? <SentenceGraph res={graphRes} /> : <p className="text-slate-500">At least two sentences are needed to build a sentence graph.</p>}
        <p className="mt-3 text-sm italic text-slate-500">Demo sentence graph (word overlap) built in the browser, not the trained model.</p></div>}
      {(tab === 3 || tab === 4) && <div className={`${panel} mt-6 p-6`}><h3 className="text-2xl font-bold">{TABS[tab]}</h3>
        <p className="mt-3 text-lg">{tab === 3 ? 'Fingerprint matching: 2 conditions' : 'Watermark: not detected (no evidence)'}</p>
        <p className="mt-2 text-sm italic text-slate-500">Placeholder from the design reference. This demo does not run fingerprint matching or watermark detection.</p></div>}
      <div className={`${panel} mt-4 border-purple/40 bg-gradient-to-br from-white/70 to-lilac/60 p-5`}>
        <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-3 text-left"><AlertTriangle size={34} className="text-amber-400" /><h3 className="flex-1 text-[26px] font-bold">Limitations</h3><ChevronDown className={`transition ${open ? '' : '-rotate-90'}`} /></button>
        {open && <ul className="mt-2 space-y-1.5 pl-12 text-[18px]">{LIMITS.map(l => <li key={l} className="flex items-start gap-3"><i className="mt-2.5 h-2.5 w-2.5 shrink-0 rounded-full bg-violet" />{l}</li>)}</ul>}
      </div>
    </>
  )
}
