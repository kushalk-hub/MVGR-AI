import { useState } from 'react'
import { BarChart3, Gauge, Layers, Network, Zap } from 'lucide-react'
import Section, { Panel, PanelTitle } from './Section'
import type { TaskName } from '../lib/api'
import { TASK_ORDER, getTaskPerformance } from '../data/modelPerformance'

function pointsToPath(points: [number, number][]): string {
  if (!points.length) return ''
  return points
    .map(([x, y], index) => {
      const px = (20 + x * 190).toFixed(1)
      const py = (125 - y * 115).toFixed(1)
      return `${index === 0 ? 'M' : 'L'}${px} ${py}`
    })
    .join(' ')
}

const Curve = ({ points, label, diagonal }: { points: [number, number][]; label: string; diagonal?: boolean }) => (
  <svg viewBox="0 0 220 150" className="w-full">
    <path d="M20 10V125H210" stroke="#cbb5f5" fill="none" />
    {[0, 1, 2, 3, 4].map(i => <path key={i} d={`M20 ${10 + i * 28.75}H210`} stroke="#eadcff" />)}
    {diagonal && <path d="M20 125L210 10" stroke="#cbb5f5" strokeDasharray="4" fill="none" />}
    <path d={pointsToPath(points)} stroke="#7C3AED" strokeWidth="2.5" fill="none" />
    <text x="215" y="140" textAnchor="end" fontSize="9" fill="#7C3AED">{label}</text>
  </svg>
)

const fmt = (n: number) => n.toFixed(4)

export default function ModelPerformance() {
  const [selectedTask, setSelectedTask] = useState<TaskName>('task1')
  const perf = getTaskPerformance(selectedTask)
  const m = perf.selectedMetrics
  const metrics = [
    { i: Zap, l: 'Val Macro-F1', v: fmt(m.macroF1) },
    { i: Gauge, l: 'Val Accuracy', v: fmt(m.accuracy) },
    { i: Layers, l: 'Precision (C1)', v: fmt(m.precisionClass1) },
    { i: Network, l: 'Recall (C1)', v: fmt(m.recallClass1) },
    { i: BarChart3, l: 'ROC-AUC', v: fmt(m.rocAuc) },
  ]
  const lab = [perf.class0Label, perf.class1Label]

  return (
    <Section id="performance" badge="Model Performance" title="Measuring Intelligence Through Evidence."
      text={`${perf.taskTitle} — Selected: ${perf.selectedModel} (${perf.fusionParameters}, threshold ${perf.decisionThreshold.toFixed(2)}).`}
      note={`Outer-validation metrics only (no independent test set exists for the four finalized tasks). ${perf.caveat}`}
      actionButton={
        <div className="flex flex-wrap gap-2">
          {TASK_ORDER.map(taskId => {
            const item = getTaskPerformance(taskId)
            const active = selectedTask === taskId
            return (
              <button
                key={taskId}
                onClick={() => setSelectedTask(taskId)}
                className={`rounded-full px-4 py-1.5 text-sm font-semibold transition ${active ? 'bg-deep text-white shadow-sm' : 'bg-lilac text-deep hover:bg-purple/30'}`}
              >
                {item.shortLabel} ({item.selectedMetrics.macroF1.toFixed(4)})
              </button>
            )
          })}
        </div>
      }>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">{metrics.map(({ i: I, l, v }) => <Panel key={l} className="flex items-center gap-3 !p-4"><I className="text-violet" size={28} /><div><p className="text-xs text-slate-500">{l}</p><p className="text-xl font-bold">{v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Panel><PanelTitle>Validation Confusion Matrix (n={perf.nValidation})</PanelTitle><div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-center text-sm">
          <span />{lab.map(l => <b key={l} className="text-xs">{l}</b>)}
          {perf.confusionMatrix.map((r, i) => [<b key={i} className="self-center pr-2 text-left text-xs">{lab[i]}</b>, ...r.map((v, j) => <div key={j} className={`rounded p-3 font-bold ${i === j ? 'bg-deep text-white' : 'bg-lilac/70'}`}>{v}</div>)])}
        </div><p className="mt-2 text-center text-xs text-slate-500">Rows: True · Columns: Predicted · Class 0 recall: {m.recallClass0.toFixed(4)}</p></Panel>
        <Panel><PanelTitle>Validation ROC Curve (Selected Fusion)</PanelTitle><Curve points={perf.rocCurve} label={`AUC = ${m.rocAuc.toFixed(4)}`} diagonal /></Panel>
        <Panel><PanelTitle>Validation Precision-Recall Curve</PanelTitle><Curve points={perf.prCurve} label={`AP = ${m.prAuc.toFixed(4)}`} /></Panel>
      </div>
      <Panel className="mt-4 overflow-x-auto"><PanelTitle>Deterministic vs GNN vs Fusion Comparison ({perf.shortLabel} Outer Validation)</PanelTitle>
        <table className="w-full min-w-[640px] text-left text-sm"><thead><tr className="bg-lilac/50">{['Method', 'Macro-F1', 'Accuracy', 'Bal. Acc', 'Precision (C1)', 'Recall (C1)', 'ROC-AUC', 'Thr'].map(h => <th key={h} className="p-2.5">{h}</th>)}</tr></thead>
          <tbody>{perf.comparison.map(r => (
            <tr key={r.method} className={`border-t border-lilac/60 ${r.isSelected ? 'bg-purple/30 font-bold' : ''}`}>
              <td className="p-2.5">{r.method}</td>
              <td className="p-2.5">{fmt(r.macroF1)}</td>
              <td className="p-2.5">{fmt(r.accuracy)}</td>
              <td className="p-2.5">{fmt(r.balancedAccuracy)}</td>
              <td className="p-2.5">{fmt(r.precisionClass1)}</td>
              <td className="p-2.5">{fmt(r.recallClass1)}</td>
              <td className="p-2.5">{fmt(r.rocAuc)}</td>
              <td className="p-2.5">{r.threshold}</td>
            </tr>
          ))}</tbody></table></Panel>
    </Section>
  )
}
