import { useEffect, useState } from 'react'
import { AlertTriangle, BarChart3, Clock, FileText, Network, ShieldCheck, Circle } from 'lucide-react'
import AnalysisTable from './AnalysisTable'
import type { Row } from './heuristics'

const card = 'rounded-[22px] border border-white/80 bg-white/75 p-5 shadow-[0_8px_24px_rgba(130,80,210,.10)] backdrop-blur-xl'
// Demo figures from the prototype — placeholders, not live statistics.
const STATS = [['Total Analyses', 1032, '+12.5%', '#7b34d4', '#ecd9fd', FileText], ['Available Reports', 827, '+8.4%', '#5b7cf0', '#dbe4ff', ShieldCheck], ['Graph Analyses', 1116, '+9.8%', '#2ec4d6', '#d4f4f8', Network], ['Unavailable Results', 216, '+4.1%', '#ee5a8a', '#ffdce8', AlertTriangle]] as const
const BASE = [30, 42, 47, 52, 74, 60, 58, 62, 70, 78, 72, 70, 80, 95, 88, 84, 90, 98, 100, 100]

function Count({ to }: { to: number }) {
  const [n, setN] = useState(0)
  useEffect(() => { const t0 = performance.now(); let id = 0; const f = (t: number) => { const p = Math.min(1, (t - t0) / 900); setN(Math.round(to * p)); if (p < 1) id = requestAnimationFrame(f) }; id = requestAnimationFrame(f); return () => cancelAnimationFrame(id) }, [to])
  return <>{n.toLocaleString()}</>
}
function Chart({ days }: { days: number }) {
  const d = BASE.slice(-Math.round(days * 20 / 30)), W = 700, x0 = 50, y0 = 210, w = W - x0 - 20, h = 190
  const pts = d.map((v, i) => [x0 + w * i / (d.length - 1), y0 - h * v / 100])
  let p = 'M' + pts[0]; for (let i = 1; i < pts.length; i++) { const a = pts[i - 1], b = pts[i], m = (a[0] + b[0]) / 2; p += `C${m},${a[1]} ${m},${b[1]} ${b[0]},${b[1]}` }
  const end = new Date(2026, 10, 11)
  return (<svg viewBox="0 0 700 250" className="w-full"><defs><linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#9a4be8" stopOpacity=".45" /><stop offset="1" stopColor="#9a4be8" stopOpacity=".05" /></linearGradient></defs>
    {[0, 20, 40, 60, 80, 100].map(v => <g key={v}><text x="38" y={y0 - h * v / 100 + 4} textAnchor="end" fontSize="12" opacity=".7">{v}</text><line x1={x0} x2={W - 20} y1={y0 - h * v / 100} y2={y0 - h * v / 100} stroke="#e5d6fa" opacity=".6" /></g>)}
    {[0, 1, 2, 3, 4, 5, 6, 7].map(k => { const i = Math.round(k * (d.length - 1) / 7), dd = new Date(end); dd.setDate(end.getDate() - Math.round((d.length - 1 - i) * days / (d.length - 1))); return <text key={k} x={pts[i][0]} y="235" textAnchor="middle" fontSize="12" opacity=".8">{dd.toLocaleString('en', { month: 'short' })} {dd.getDate()}</text> })}
    <path d={`${p}L${pts[pts.length - 1][0]},${y0}L${x0},${y0}Z`} fill="url(#ar)" /><path d={p} fill="none" stroke="#7b24d8" strokeWidth="2.5" />
    {pts.map((q, i) => <circle key={i} cx={q[0]} cy={q[1]} r="4.5" fill="#7b24d8" stroke="#fff" strokeWidth="1.5" />)}</svg>)
}

export default function Overview({ rows, goHistory, openReport }: { rows: Row[]; goHistory: () => void; openReport: (r: Row) => void }) {
  const [days, setDays] = useState(30)
  const ok = rows.filter(r => r.available).length, v = rows.length ? ok / rows.length * 100 : 0
  return (
    <>
      <div className="dash-banner relative mt-5 overflow-hidden rounded-[26px] p-6 text-ink sm:p-8">
        <span className="inline-block rounded-full bg-white/85 px-4 py-1.5 font-semibold">✦ Welcome Back!</span>
        <h1 className="mt-3 text-3xl font-extrabold tracking-tight sm:text-[40px]">Welcome to <b className="text-[#8b2fe0]">MVGR-AI</b> 👋</h1>
        <h2 className="mt-2.5 max-w-xl text-lg font-semibold sm:text-[21px]">Explore the power of multi-view graph representation learning.</h2>
        <p className="mt-3 max-w-xl text-[#3b2f62]">〰 Analyze text, explore graph intelligence and discover evidence-backed insights.</p>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-4 xl:grid-cols-4">{STATS.map(([l, n, pct, c, bg, I], k) => (
        <div key={l} className={`${card} relative min-h-[120px] overflow-hidden`}><div className="flex items-center justify-between"><I size={34} style={{ color: c }} strokeWidth={1.7} /><span className={`rounded-full px-2.5 py-1 text-[13px] font-bold ${k < 3 ? 'bg-[#dcf7e6] text-[#12823f]' : 'bg-[#ffdce8] text-[#d4234f]'}`}>↑ {pct}</span></div>
          <strong className="mt-2 block text-[28px]"><Count to={n} /></strong><span className="text-sm text-slate-500">{l}</span>
          <svg viewBox="0 0 100 40" preserveAspectRatio="none" className="absolute bottom-0 right-0 h-[60px] w-[55%]"><path d="M0 36C20 30 30 34 45 26S70 20 100 4V40H0Z" fill={bg} /><path d="M0 36C20 30 30 34 45 26S70 20 100 4" fill="none" stroke={c} strokeWidth="1.6" /></svg></div>))}</div>
      <div className="mt-4 grid gap-4 lg:grid-cols-[1.65fr_1fr]">
        <div className={card}><div className="mb-2 flex items-center gap-2.5 text-[17px] font-bold"><BarChart3 className="text-violet" size={22} />Analysis Activity
          <select value={days} onChange={e => setDays(+e.target.value)} className="ml-auto rounded-xl bg-lilac px-3 py-1.5 text-sm font-semibold"><option value={30}>Last 30 Days</option><option value={14}>Last 14 Days</option><option value={7}>Last 7 Days</option></select></div><Chart days={days} /></div>
        <div className={card}><div className="mb-2 flex items-center gap-2.5 text-[17px] font-bold"><Circle className="text-violet" size={22} />Analysis Status Distribution</div>
          <div className="flex flex-wrap items-center justify-center gap-6 pt-4"><svg viewBox="0 0 200 200" width="180"><circle cx="100" cy="100" r="70" fill="none" stroke="#d5b3f8" strokeWidth="26" /><circle cx="100" cy="100" r="70" fill="none" stroke="#8b3fe0" strokeWidth="26" strokeDasharray={`${440 * v / 100} 440`} transform="rotate(-90 100 100)" />
            <text x="100" y="106" textAnchor="middle" fontSize="30" fontWeight="800" fill="currentColor">{v.toFixed(1)}%</text><text x="100" y="128" textAnchor="middle" fontSize="14" fill="currentColor">Available</text></svg>
            <div className="space-y-3.5 text-[14.5px]"><div><i className="mr-2 inline-block h-3 w-3 rounded-full bg-[#8b3fe0]" />Available ({v.toFixed(1)}%)</div><div><i className="mr-2 inline-block h-3 w-3 rounded-full bg-[#d5b3f8]" />Unavailable ({(100 - v).toFixed(1)}%)</div></div></div></div>
      </div>
      <div className={`${card} mt-4`}><div className="mb-2 flex items-center gap-2.5 text-[17px] font-bold"><Clock className="text-violet" size={22} />Recent Analyses<button onClick={goHistory} className="ml-auto font-bold text-violet">View All →</button></div><AnalysisTable rows={rows.slice(0, 5)} onView={openReport} /></div>
      <p className="mt-3 text-xs italic text-slate-500">Overview figures are demo placeholders, not live statistics.</p>
    </>
  )
}
