import { BarChart3, Gauge, Layers, Network, Zap } from 'lucide-react'
import Section, { Panel, PanelTitle } from './Section'

const metrics = [{ i: Gauge, l: 'Accuracy', v: '95.4%' }, { i: Layers, l: 'Precision', v: '95.6%' }, { i: Network, l: 'Recall', v: '95.1%' }, { i: Zap, l: 'F1-score', v: '95.3%' }, { i: BarChart3, l: 'ROC-AUC', v: '98.7%' }]
const cm = [[953, 24, 23], [18, 960, 22], [20, 27, 953]]
const lab = ['AI', 'Human', 'Para']
const cmp = [['BERT', '93.1%', '93.4%', '92.7%', '93.0%', '0.974'], ['RoBERTa', '94.2%', '94.5%', '94.1%', '94.3%', '0.979'], ['Graph-based', '94.8%', '95.0%', '94.6%', '94.8%', '0.984'], ['MVGR-AI (Ours)', '95.4%', '95.6%', '95.1%', '95.3%', '0.987']]
const Curve = ({ d, label }: { d: string; label: string }) => (
  <svg viewBox="0 0 220 150" className="w-full"><path d="M20 10V125H210" stroke="#cbb5f5" fill="none" />{[0, 1, 2, 3, 4].map(i => <path key={i} d={`M20 ${10 + i * 28.75}H210`} stroke="#eadcff" />)}
    <path d="M20 125L210 10" stroke="#cbb5f5" strokeDasharray="4" fill="none" /><path d={d} stroke="#7C3AED" strokeWidth="2.5" fill="none" /><text x="215" y="140" textAnchor="end" fontSize="9" fill="#7C3AED">{label}</text></svg>)

export default function ModelPerformance() {
  return (
    <Section id="performance" badge="Model Performance" title="Measuring Intelligence Through Evidence." text="Comprehensive evaluation results on the multi-view graph learning model."
      note="All metrics shown are illustrative placeholders from the design reference, not measured results.">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">{metrics.map(({ i: I, l, v }) => <Panel key={l} className="flex items-center gap-3 !p-4"><I className="text-violet" size={28} /><div><p className="text-xs text-slate-500">{l}</p><p className="text-xl font-bold">{v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Panel><PanelTitle>Confusion Matrix</PanelTitle><div className="grid grid-cols-[auto_1fr_1fr_1fr] gap-1 text-center text-sm">
          <span />{lab.map(l => <b key={l}>{l}</b>)}
          {cm.map((r, i) => [<b key={i} className="self-center pr-2 text-left">{lab[i]}</b>, ...r.map((v, j) => <div key={j} className={`rounded p-3 font-bold ${i === j ? 'bg-deep text-white' : 'bg-lilac/70'}`}>{v}</div>)])}
        </div><p className="mt-2 text-center text-xs text-slate-500">Rows: True · Columns: Predicted</p></Panel>
        <Panel><PanelTitle>ROC Curve</PanelTitle><Curve d="M20 125C24 40 45 18 210 12" label="AUC = 0.987" /></Panel>
        <Panel><PanelTitle>Precision-Recall Curve</PanelTitle><Curve d="M20 14L180 16C198 20 204 60 208 122" label="AP = 0.986" /></Panel>
      </div>
      <Panel className="mt-4 overflow-x-auto"><PanelTitle>Model Comparison</PanelTitle>
        <table className="w-full min-w-[560px] text-left text-sm"><thead><tr className="bg-lilac/50">{['Method', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'].map(h => <th key={h} className="p-2.5">{h}</th>)}</tr></thead>
          <tbody>{cmp.map((r, i) => <tr key={r[0]} className={`border-t border-lilac/60 ${i === 3 ? 'bg-purple/30 font-bold' : ''}`}>{r.map((c, j) => <td key={j} className="p-2.5">{c}</td>)}</tr>)}</tbody></table></Panel>
    </Section>
  )
}
