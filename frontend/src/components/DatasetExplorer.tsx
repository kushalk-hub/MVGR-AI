import { Bot, Database, FileText, Repeat, User } from 'lucide-react'
import Section, { Panel, PanelTitle } from './Section'

const top = [{ i: FileText, l: 'Total Samples', v: '30,000' }, { i: Bot, l: 'AI-generated', v: '10,000' }, { i: User, l: 'Human-written', v: '10,000' }, { i: Repeat, l: 'Paraphrased', v: '10,000' }]
const split = [{ l: 'Training Set', v: '24,000 (80%)' }, { l: 'Validation Set', v: '3,000 (10%)' }, { l: 'Testing Set', v: '3,000 (10%)' }]
const bars = (rows: [string, number][]) => rows.map(([l, p]) => (
  <div key={l} className="mb-2.5 flex items-center gap-3 text-sm"><span className="w-20 shrink-0">{l}</span><div className="h-3 flex-1 rounded bg-lilac/60"><div className="h-3 rounded bg-purple" style={{ width: `${p}%` }} /></div><span className="w-10 text-right">{p}%</span></div>))
const rows = [['1', 'The rapid development of large language models ...', 'AI-generated', 'Web', 'text-pink-500'], ['2', 'Recent studies show that graph learning can ...', 'Human-written', 'Academic', 'text-violet'], ['3', 'The model was rephrased to improve the fluency ...', 'Paraphrased', 'Web', 'text-emerald-500']]

export default function DatasetExplorer() {
  return (
    <Section id="dataset" badge="Dataset Explorer" title="The Data Behind Intelligence." text="A diverse and balanced dataset for studying AI-generated, human-written and paraphrased text."
      note="Dataset figures are illustrative placeholders from the design reference, not published statistics.">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{top.map(({ i: I, l, v }) => <Panel key={l} className="flex items-center gap-3 !p-4"><I className="text-violet" size={30} /><div><p className="text-xs text-slate-500">{l}</p><p className="text-xl font-bold">{v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 md:grid-cols-3">{split.map(s => <Panel key={s.l} className="flex items-center gap-3 !p-4"><Database className="text-violet" size={28} /><div><p className="text-xs text-slate-500">{s.l}</p><p className="text-lg font-bold">{s.v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Panel><PanelTitle>Data Distribution</PanelTitle><div className="flex items-center gap-5">
          <div className="grid h-32 w-32 shrink-0 place-items-center rounded-full" style={{ background: 'conic-gradient(#C084FC 0 33.3%, #7C3AED 33.3% 66.6%, #F0ABFC 66.6% 100%)' }}><div className="grid h-20 w-20 place-items-center rounded-full bg-white text-center text-sm font-bold leading-tight">30,000<br /><span className="text-[10px] font-normal text-slate-500">Samples</span></div></div>
          <ul className="space-y-1.5 text-sm">{[['AI-generated', '#7C3AED'], ['Human-written', '#C084FC'], ['Paraphrased', '#F0ABFC']].map(([n, c]) => <li key={n} className="flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full" style={{ background: c }} />{n} 33.3%</li>)}</ul></div></Panel>
        <Panel><PanelTitle>Dataset Split</PanelTitle>{bars([['Train', 80], ['Validation', 10], ['Test', 10]])}</Panel>
        <Panel><PanelTitle>Source Distribution</PanelTitle>{bars([['Web Text', 40], ['Academic', 25], ['News', 20], ['Other', 15]])}</Panel>
      </div>
      <Panel className="mt-4 overflow-x-auto"><PanelTitle>Dataset Preview</PanelTitle>
        <table className="w-full min-w-[560px] text-left text-sm"><thead><tr className="bg-lilac/50"><th className="p-2.5">#</th><th>Text (Truncated)</th><th>Label</th><th>Source</th></tr></thead>
          <tbody>{rows.map(r => <tr key={r[0]} className="border-t border-lilac/60"><td className="p-2.5">{r[0]}</td><td>{r[1]}</td><td className={`font-semibold ${r[4]}`}>● {r[2]}</td><td>{r[3]}</td></tr>)}</tbody></table></Panel>
    </Section>
  )
}
