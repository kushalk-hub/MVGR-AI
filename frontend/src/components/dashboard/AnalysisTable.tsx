import { ArrowRight } from 'lucide-react'
import type { Row } from './heuristics'
import { fmtShort } from './data'

const Tag = ({ ok }: { ok: boolean }) => <span className={`inline-block rounded-full px-3.5 py-1 text-[13.5px] font-semibold ${ok ? 'bg-[#dcf7e6] text-[#12823f]' : 'bg-[#ffdce6] text-[#d4234f]'}`}>{ok ? 'Available' : 'Unavailable'}</span>
export default function AnalysisTable({ rows, onView }: { rows: Row[]; onView: (r: Row) => void }) {
  return (
    <div className="overflow-x-auto"><table className="w-full min-w-[720px] text-left text-[14.5px]">
      <thead><tr className="border-b border-lilac">{['Analysis ID', 'Input Preview', 'Classification', 'Graph', 'Date', 'Action'].map(h => <th key={h} className="p-2.5 font-semibold">{h}</th>)}</tr></thead>
      <tbody>{rows.map(r => <tr key={r.id} className="border-b border-lilac/60 last:border-0">
        <td className="p-2.5">{r.id}{r.isDemo && <span className="ml-1.5 rounded-full bg-lilac/70 px-2 py-0.5 text-[11px] font-semibold text-deep">Demo</span>}</td><td className="p-2.5">{r.preview}</td><td className="p-2.5"><Tag ok={r.available} /></td><td className="p-2.5"><Tag ok={r.graph} /></td><td className="p-2.5">{fmtShort(r.ts)}</td>
        <td className="p-2.5"><button onClick={() => onView(r)} className="inline-flex items-center gap-1 rounded-full bg-gradient-to-b from-[#8d44e8] to-[#6d28c9] px-4 py-1.5 text-sm font-semibold text-white">View <ArrowRight size={14} /></button></td></tr>)}
        {!rows.length && <tr><td colSpan={6} className="p-4 text-center text-slate-500">No analyses match your search.</td></tr>}</tbody></table></div>
  )
}
