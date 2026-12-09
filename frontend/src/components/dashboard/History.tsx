import { useState } from 'react'
import { ArrowRight, Check, ChevronDown, ChevronLeft, ChevronRight, Search, X } from 'lucide-react'
import type { Row } from './heuristics'
import { fmtShort } from './data'

const PER = 5
const Pill = ({ ok }: { ok: boolean }) => <span className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-[16px] font-semibold ${ok ? 'bg-[#d9f7e4] text-[#12823f]' : 'bg-[#ffdce6] text-[#d4234f]'}`}>{ok ? <Check size={18} strokeWidth={3} /> : <X size={18} strokeWidth={3} />}{ok ? 'Available' : 'Unavailable'}</span>
const box = 'rounded-full border border-lilac bg-white/90 shadow-sm'
function pageList(cur: number, n: number): (number | '…')[] {
  if (n <= 6) return Array.from({ length: n }, (_, i) => i + 1)
  if (cur <= 3) return [1, 2, 3, '…', n]
  if (cur >= n - 2) return [1, '…', n - 2, n - 1, n]
  return [1, '…', cur - 1, cur, cur + 1, '…', n]
}
function Sel({ value, onChange, children }: { value: string | number; onChange: (v: string) => void; children: React.ReactNode }) {
  return <div className="relative"><select value={value} onChange={e => onChange(e.target.value)} className={`${box} w-full appearance-none py-3.5 pl-6 pr-12 text-[18px] font-bold outline-none`}>{children}</select><ChevronDown className="pointer-events-none absolute right-5 top-1/2 -translate-y-1/2" size={22} /></div>
}

export default function History({ rows, onView, persistedCount }: { rows: Row[]; onView: (r: Row) => void; persistedCount?: number }) {
  const [q, setQ] = useState(''), [status, setStatus] = useState('all'), [range, setRange] = useState(30), [page, setPage] = useState(1)
  const latest = Math.max(0, ...rows.map(r => r.ts)) // range is measured back from the newest record
  const list = rows.filter(r => (r.id + r.text).toLowerCase().includes(q.toLowerCase())
    && (status === 'all' || (status === 'ok' ? r.available && r.graph : !r.available || !r.graph))
    && r.ts >= latest - range * 86400000)
  const pages = Math.max(1, Math.ceil(list.length / PER)), cur = Math.min(page, pages), view = list.slice((cur - 1) * PER, cur * PER)
  const pg = (n: number) => setPage(Math.min(pages, Math.max(1, n)))
  return (
    <>
      <div className="grid gap-4 md:grid-cols-[1.9fr_1fr_1fr]">
        <label className={`${box} flex items-center gap-3 px-5 py-3.5`}><Search size={24} /><input value={q} onChange={e => { setQ(e.target.value); setPage(1) }} placeholder="Search by Analysis ID or text..." className="min-w-0 flex-1 bg-transparent text-[17px] outline-none" /></label>
        <Sel value={status} onChange={v => { setStatus(v); setPage(1) }}><option value="all">All Statuses</option><option value="ok">Available</option><option value="bad">Unavailable</option></Sel>
        <Sel value={range} onChange={v => { setRange(+v); setPage(1) }}><option value={30}>Last 30 Days</option><option value={14}>Last 14 Days</option><option value={7}>Last 7 Days</option></Sel>
      </div>
      <div className="mt-5 overflow-x-auto rounded-[28px] border border-white/80 bg-white/75 p-2.5 shadow-[0_12px_36px_rgba(147,51,234,.10)] backdrop-blur-xl">
        <table className="w-full min-w-[820px] text-left text-[17px]">
          <thead><tr className="bg-lilac/60 text-[18px]">{['Analysis ID', 'Input Preview', 'Classification', 'Graph', 'Date', 'Action'].map((h, i) => <th key={h} className={`p-4 font-bold ${i === 0 ? 'rounded-l-2xl' : ''} ${i === 5 ? 'rounded-r-2xl text-center' : ''}`}>{h}</th>)}</tr></thead>
          <tbody>{view.map(r => <tr key={r.id} className="border-b border-lilac/60 last:border-0">
            <td className="p-4 font-medium">{r.id}{r.isDemo && <span className="ml-2 rounded-full bg-lilac/70 px-2 py-0.5 text-xs font-semibold text-deep">Demo</span>}</td><td className="p-4">{r.preview}</td><td className="p-3"><Pill ok={r.available} /></td><td className="p-3"><Pill ok={r.graph} /></td><td className="p-4">{fmtShort(r.ts)}</td>
            <td className="p-3 text-center"><button onClick={() => onView(r)} className="inline-flex items-center gap-2 rounded-full border border-purple/50 bg-lilac/60 px-6 py-2 font-bold text-deep transition hover:-translate-y-0.5">View <ArrowRight size={18} /></button></td></tr>)}
            {!view.length && <tr><td colSpan={6} className="p-8 text-center text-slate-500">No analyses match your filters.</td></tr>}</tbody></table>
      </div>
      {rows.some(r => r.isDemo) && <p className="mt-3 text-xs italic text-slate-500">Records labelled “Demo” are demonstration placeholders, not persisted user analyses. Live analyses created through the backend use backend-generated AN-IDs and survive a page refresh.{(persistedCount ?? 0) === 0 ? ' No persisted analyses exist yet — submit a text on Analyze Text to create the first one.' : ` ${persistedCount} persisted ${persistedCount === 1 ? 'analysis is' : 'analyses are'} stored on the backend.`}</p>}
      <div className="mt-6 flex items-center justify-center gap-2.5">
        <button aria-label="Previous page" onClick={() => pg(cur - 1)} className="p-2"><ChevronLeft /></button>
        {pageList(cur, pages).map((p, i) => p === '…' ? <span key={i} className="px-2 text-slate-500">…</span> :
          <button key={i} onClick={() => pg(p)} className={`h-12 w-12 rounded-xl text-lg font-bold ${p === cur ? 'bg-gradient-to-b from-deep to-[#5b21b6] text-white shadow-lg shadow-violet/30' : 'border border-lilac bg-white/90'}`}>{p}</button>)}
        <button aria-label="Next page" onClick={() => pg(cur + 1)} className="p-2"><ChevronRight /></button>
      </div>
    </>
  )
}
