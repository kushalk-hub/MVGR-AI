import { useState } from 'react'
import { AlertCircle, BarChart3, CheckCircle2, Gauge, Layers, Network, ShieldCheck, Zap } from 'lucide-react'
import Section, { Panel } from './Section'
import type { TaskName } from '../lib/api'
import { TASK_ORDER, getTaskPerformance, type ModelComparisonRow, type TaskValidationPerformance } from '../data/modelPerformance'
import './ModelPerformance.css'

const fmt = (n: number) => n.toFixed(4)
const pct = (n: number) => `${(n * 100).toFixed(1)}%`

const PLOT = {
  width: 320,
  height: 230,
  left: 52,
  right: 16,
  top: 16,
  bottom: 38,
} as const

const PLOT_W = PLOT.width - PLOT.left - PLOT.right
const PLOT_H = PLOT.height - PLOT.top - PLOT.bottom

function mapPoint([x, y]: [number, number]): [number, number] {
  return [PLOT.left + x * PLOT_W, PLOT.top + (1 - y) * PLOT_H]
}

function pointsToLinePath(points: [number, number][]): string {
  if (!points.length) return ''
  return points
    .map((pt, index) => {
      const [px, py] = mapPoint(pt)
      return `${index === 0 ? 'M' : 'L'}${px.toFixed(1)} ${py.toFixed(1)}`
    })
    .join(' ')
}

function pointsToAreaPath(points: [number, number][]): string {
  if (!points.length) return ''
  const line = pointsToLinePath(points)
  const [lastX] = mapPoint(points[points.length - 1])
  const [firstX] = mapPoint(points[0])
  const baseY = (PLOT.top + PLOT_H).toFixed(1)
  return `${line} L${lastX.toFixed(1)} ${baseY} L${firstX.toFixed(1)} ${baseY} Z`
}

interface CurveCardProps {
  title: string
  badge: string
  points: [number, number][]
  xLabel: string
  yLabel: string
  legendPrimary: string
  legendBaseline: string
  baselineType: 'diagonal' | 'horizontal'
  baselineY?: number
  footerText: string
  gradientId: string
}

function MetricCurveCard({
  title,
  badge,
  points,
  xLabel,
  yLabel,
  legendPrimary,
  legendBaseline,
  baselineType,
  baselineY = 0.5,
  footerText,
  gradientId,
}: CurveCardProps) {
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  const baseYCoord = PLOT.top + (1 - baselineY) * PLOT_H
  const lastPt = points[points.length - 1]
  const [endX, endY] = lastPt ? mapPoint(lastPt) : [PLOT.left, PLOT.top + PLOT_H]

  return (
    <Panel className="flex h-full flex-col justify-between border-white/80 bg-white/75 p-6 shadow-[0_12px_32px_rgba(124,58,237,0.09)] transition-all duration-200 hover:shadow-[0_16px_40px_rgba(124,58,237,0.14)]">
      <div>
        <div className="mb-4 flex items-center justify-between gap-2">
          <h3 className="mp-chart-title text-ink">{title}</h3>
          <span className="mp-mono shrink-0 rounded-full border border-purple/30 bg-lilac/70 px-3 py-1 text-xs font-semibold text-deep">
            {badge}
          </span>
        </div>

        <div className="rounded-2xl border border-lilac/60 bg-white/70 p-2.5">
          <svg
            viewBox={`0 0 ${PLOT.width} ${PLOT.height}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label={`${title} (${badge})`}
          >
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#7C3AED" stopOpacity="0.22" />
                <stop offset="100%" stopColor="#C084FC" stopOpacity="0.02" />
              </linearGradient>
            </defs>

            {/* Horizontal & Vertical Gridlines + Ticks */}
            {ticks.map(t => {
              const x = PLOT.left + t * PLOT_W
              const y = PLOT.top + (1 - t) * PLOT_H
              return (
                <g key={t}>
                  <line
                    x1={PLOT.left}
                    x2={PLOT.left + PLOT_W}
                    y1={y}
                    y2={y}
                    stroke="#ede9fe"
                    strokeWidth="1"
                  />
                  <line
                    x1={x}
                    x2={x}
                    y1={PLOT.top}
                    y2={PLOT.top + PLOT_H}
                    stroke="#f3e8ff"
                    strokeWidth="1"
                  />
                  <text
                    x={PLOT.left - 7}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="#64748b"
                    className="mp-axis-tick"
                  >
                    {t.toFixed(2)}
                  </text>
                  <text
                    x={x}
                    y={PLOT.top + PLOT_H + 14}
                    textAnchor="middle"
                    fill="#64748b"
                    className="mp-axis-tick"
                  >
                    {t.toFixed(2)}
                  </text>
                </g>
              )
            })}

            {/* Axes */}
            <path
              d={`M${PLOT.left} ${PLOT.top} V${PLOT.top + PLOT_H} H${PLOT.left + PLOT_W}`}
              stroke="#c4b5fd"
              strokeWidth="1.4"
              fill="none"
            />

            {/* Reference Baseline */}
            {baselineType === 'diagonal' ? (
              <line
                x1={PLOT.left}
                y1={PLOT.top + PLOT_H}
                x2={PLOT.left + PLOT_W}
                y2={PLOT.top}
                stroke="#a78bfa"
                strokeWidth="1.3"
                strokeDasharray="4 3"
              />
            ) : (
              <line
                x1={PLOT.left}
                y1={baseYCoord}
                x2={PLOT.left + PLOT_W}
                y2={baseYCoord}
                stroke="#a78bfa"
                strokeWidth="1.3"
                strokeDasharray="4 3"
              />
            )}

            {/* Area & Curve */}
            <path d={pointsToAreaPath(points)} fill={`url(#${gradientId})`} />
            <path
              d={pointsToLinePath(points)}
              stroke="#7C3AED"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              fill="none"
            />
            <circle cx={endX} cy={endY} r="3" fill="#7C3AED" stroke="#ffffff" strokeWidth="1.2" />

            {/* Axis Titles */}
            <text
              x={PLOT.left + PLOT_W / 2}
              y={PLOT.height - 5}
              textAnchor="middle"
              fill="#475569"
              className="mp-axis-text"
            >
              {xLabel}
            </text>
            <text
              x={11}
              y={PLOT.top + PLOT_H / 2}
              textAnchor="middle"
              fill="#475569"
              className="mp-axis-text"
              transform={`rotate(-90 11 ${PLOT.top + PLOT_H / 2})`}
            >
              {yLabel}
            </text>
          </svg>

          {/* Clean Legend Bar Below Plot */}
          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 border-t border-lilac/50 px-2 pt-2 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5 font-medium text-ink">
              <span className="h-0.5 w-4 rounded-full bg-deep" />
              {legendPrimary}
            </span>
            <span className="inline-flex items-center gap-1.5 font-normal text-slate-500">
              <span className="w-4 border-t border-dashed border-purple" />
              {legendBaseline}
            </span>
          </div>
        </div>
      </div>

      <p className="mp-caption mt-3 text-center text-slate-500">{footerText}</p>
    </Panel>
  )
}

function ConfusionMatrixCard({ perf }: { perf: TaskValidationPerformance }) {
  const lab = [perf.class0Label, perf.class1Label]
  const [[tn, fp], [fn, tp]] = perf.confusionMatrix
  const total = perf.nValidation
  const cellTags = [
    ['TN', 'FP'],
    ['FN', 'TP'],
  ] as const

  return (
    <Panel className="flex h-full flex-col justify-between border-white/80 bg-white/75 p-6 shadow-[0_12px_32px_rgba(124,58,237,0.09)] transition-all duration-200 hover:shadow-[0_16px_40px_rgba(124,58,237,0.14)]">
      <div>
        <div className="mb-4 flex items-center justify-between gap-2">
          <h3 className="mp-chart-title text-ink">Validation Confusion Matrix</h3>
          <span className="mp-mono shrink-0 rounded-full border border-purple/30 bg-lilac/70 px-3 py-1 text-xs font-semibold text-deep">
            n = {total}
          </span>
        </div>

        <div className="rounded-2xl border border-lilac/60 bg-white/70 p-3.5">
          <div className="grid grid-cols-[auto_1fr_1fr] items-center gap-2.5">
            <span />
            <div className="col-span-2 text-center text-[11px] font-semibold tracking-wide text-slate-500">
              Predicted Class
            </div>

            <div className="pr-1 text-right text-[11px] font-semibold tracking-wide text-slate-500">
              Actual
            </div>
            {lab.map(l => (
              <div
                key={l}
                className="truncate rounded-lg bg-lilac/40 px-2 py-1 text-center text-xs font-semibold text-ink"
                title={l}
              >
                {l}
              </div>
            ))}

            {perf.confusionMatrix.map((row, i) => [
              <div
                key={`row-label-${i}`}
                className="flex h-full items-center justify-end pr-1 text-right text-xs font-semibold text-ink"
                title={lab[i]}
              >
                <span className="max-w-[74px] leading-tight">{lab[i]}</span>
              </div>,
              ...row.map((val, j) => {
                const isDiag = i === j
                const share = total ? (val / total) * 100 : 0
                return (
                  <div
                    key={`${i}-${j}`}
                    className={`flex min-h-[86px] flex-col items-center justify-center rounded-xl border p-3 transition-transform duration-150 hover:scale-[1.02] ${
                      isDiag
                        ? 'border-deep/30 bg-gradient-to-br from-deep to-violet text-white shadow-md shadow-violet/20'
                        : 'border-purple/25 bg-lilac/55 text-ink'
                    }`}
                  >
                    <span className={`text-[11px] font-semibold tracking-wide ${isDiag ? 'text-purple-100' : 'text-slate-500'}`}>
                      {cellTags[i][j]}
                    </span>
                    <span className="mp-mono mt-0.5 text-2xl font-bold leading-none">
                      {val}
                    </span>
                    <span className={`mp-mono mt-1 text-[11px] font-normal ${isDiag ? 'text-purple-100' : 'text-slate-600'}`}>
                      {share.toFixed(1)}%
                    </span>
                  </div>
                )
              }),
            ])}
          </div>
        </div>
      </div>

      <div className="mp-caption mt-3 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-slate-500">
        <span>
          {perf.class0Label} recall: <span className="mp-mono font-semibold text-ink">{fmt(perf.selectedMetrics.recallClass0)}</span> ({tn}/{tn + fp})
        </span>
        <span aria-hidden>·</span>
        <span>
          {perf.class1Label} recall: <span className="mp-mono font-semibold text-ink">{fmt(perf.selectedMetrics.recallClass1)}</span> ({tp}/{fn + tp})
        </span>
      </div>
    </Panel>
  )
}

function ComparisonTableCard({
  shortLabel,
  rows,
}: {
  shortLabel: string
  rows: ModelComparisonRow[]
}) {
  return (
    <Panel className="mt-5 overflow-hidden border-white/80 bg-white/75 p-6 shadow-[0_12px_32px_rgba(124,58,237,0.09)]">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <h3 className="mp-section-heading text-ink">Deterministic vs GNN vs Fusion Comparison</h3>
        <span className="rounded-full border border-purple/30 bg-lilac/70 px-3 py-1 text-xs font-semibold text-deep">
          {shortLabel} · Outer Validation
        </span>
      </div>

      <div className="overflow-x-auto rounded-2xl border border-lilac/70 bg-white/60">
        <table className="w-full min-w-[700px] text-left">
          <thead>
            <tr className="mp-table-th border-b border-lilac bg-lilac/55 text-ink">
              <th className="px-4 py-3">Method</th>
              <th className="px-3 py-3 text-right">Macro-F1</th>
              <th className="px-3 py-3 text-right">Accuracy</th>
              <th className="px-3 py-3 text-right">Bal. Acc</th>
              <th className="px-3 py-3 text-right">Precision (C1)</th>
              <th className="px-3 py-3 text-right">Recall (C1)</th>
              <th className="px-3 py-3 text-right">ROC-AUC</th>
              <th className="px-4 py-3 text-right">Thr</th>
            </tr>
          </thead>
          <tbody className="mp-table-td divide-y divide-lilac/60 text-slate-700">
            {rows.map(r => (
              <tr
                key={r.method}
                className={`transition-colors ${
                  r.isSelected
                    ? 'bg-gradient-to-r from-lilac/70 via-purple/20 to-lilac/40 font-medium text-ink'
                    : 'hover:bg-lilac/25'
                }`}
              >
                <td className="px-4 py-3">
                  <div className="flex items-center gap-2">
                    <span className={r.isSelected ? 'font-semibold text-ink' : ''}>{r.method}</span>
                    {r.isSelected && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-deep px-2.5 py-0.5 text-[11px] font-semibold text-white">
                        <CheckCircle2 size={11} />
                        Selected
                      </span>
                    )}
                  </div>
                </td>
                <td className={`mp-mono px-3 py-3 text-right ${r.isSelected ? 'font-bold text-deep' : ''}`}>
                  {fmt(r.macroF1)}
                </td>
                <td className="mp-mono px-3 py-3 text-right">{fmt(r.accuracy)}</td>
                <td className="mp-mono px-3 py-3 text-right">{fmt(r.balancedAccuracy)}</td>
                <td className="mp-mono px-3 py-3 text-right">{fmt(r.precisionClass1)}</td>
                <td className="mp-mono px-3 py-3 text-right">{fmt(r.recallClass1)}</td>
                <td className="mp-mono px-3 py-3 text-right">{fmt(r.rocAuc)}</td>
                <td className="mp-mono px-4 py-3 text-right">{r.threshold}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  )
}

export default function ModelPerformance() {
  const [selectedTask, setSelectedTask] = useState<TaskName>('task1')
  const perf = getTaskPerformance(selectedTask)
  const m = perf.selectedMetrics

  const metrics = [
    {
      icon: Zap,
      label: 'Val Macro-F1',
      value: fmt(m.macroF1),
      sub: 'OOF-selected target',
    },
    {
      icon: Gauge,
      label: 'Val Accuracy',
      value: fmt(m.accuracy),
      sub: `Bal. acc ${fmt(m.balancedAccuracy)}`,
    },
    {
      icon: Layers,
      label: 'Precision (C1)',
      value: fmt(m.precisionClass1),
      sub: `Class 1: ${perf.class1Label}`,
    },
    {
      icon: Network,
      label: 'Recall (C1)',
      value: fmt(m.recallClass1),
      sub: `C0 recall ${fmt(m.recallClass0)}`,
    },
    {
      icon: BarChart3,
      label: 'ROC-AUC',
      value: fmt(m.rocAuc),
      sub: `PR-AUC ${fmt(m.prAuc)}`,
    },
  ]

  const posPrevalence = perf.nValidation ? perf.class1Count / perf.nValidation : 0.5
  const isImbalanced = selectedTask === 'task5'

  return (
    <Section
      id="performance"
      badge="Model Performance"
      title="Measuring Intelligence Through Evidence."
      text={`${perf.taskTitle} — Selected: ${perf.selectedModel} (${perf.fusionParameters}, threshold ${perf.decisionThreshold.toFixed(2)}).`}
      note={`Outer-validation metrics only (no independent test set exists for the four finalized tasks). ${perf.caveat}`}
      actionButton={
        <div className="mp-scope space-y-3">
          {/* Task Selection Tabs */}
          <div
            className="inline-flex flex-wrap gap-1.5 rounded-2xl border border-white/80 bg-white/65 p-1.5 shadow-[0_8px_24px_rgba(147,51,234,0.08)] backdrop-blur-xl"
            role="tablist"
            aria-label="Validation tasks"
          >
            {TASK_ORDER.map(taskId => {
              const item = getTaskPerformance(taskId)
              const active = selectedTask === taskId
              return (
                <button
                  key={taskId}
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSelectedTask(taskId)}
                  className={`mp-tab inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 transition-all duration-150 ${
                    active
                      ? 'bg-gradient-to-r from-deep to-violet text-white shadow-md shadow-violet/25'
                      : 'text-slate-700 hover:bg-lilac/60 hover:text-deep'
                  }`}
                >
                  <span>{item.shortLabel}</span>
                  <span
                    className={`mp-mono rounded-full px-2 py-0.5 text-xs font-semibold ${
                      active ? 'bg-white/20 text-white' : 'bg-lilac/80 text-deep'
                    }`}
                  >
                    {item.selectedMetrics.macroF1.toFixed(4)}
                  </span>
                </button>
              )
            })}
          </div>

          {/* Active Task & Fusion Configuration Strip */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/80 bg-white/70 px-5 py-3.5 shadow-[0_8px_24px_rgba(147,51,237,0.07)] backdrop-blur-xl">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2.5">
                <h3 className="mp-section-heading text-ink">{perf.taskTitle}</h3>
                <span className="rounded-full bg-lilac px-2.5 py-0.5 text-xs font-semibold text-deep">
                  {perf.selectedModel}
                </span>
              </div>
              <p className="mp-description mt-1 text-slate-600">
                {perf.cohortDescription} · Fusion: <span className="font-medium text-ink">{perf.fusionParameters}</span> · Threshold{' '}
                <span className="mp-mono font-medium text-ink">{perf.decisionThreshold.toFixed(2)}</span>
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2 text-xs font-semibold">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-purple/30 bg-lilac/70 px-3 py-1 text-deep">
                <ShieldCheck size={14} />
                Outer Validation · Test Set: 0
              </span>
            </div>
          </div>
        </div>
      }
    >
      <div className="mp-scope">
        {/* Equal-Height KPI Cards */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
          {metrics.map(({ icon: Icon, label, value, sub }) => (
            <Panel
              key={label}
              className="flex h-full flex-col justify-between border-white/85 bg-white/75 !p-5 shadow-[0_10px_28px_rgba(124,58,237,0.09)] transition-all duration-200 hover:-translate-y-0.5 hover:border-purple/50 hover:shadow-[0_16px_36px_rgba(124,58,237,0.16)]"
            >
              <div className="flex items-start justify-between gap-3">
                <p className="mp-kpi-label text-slate-500">{label}</p>
                <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-lilac/80 text-violet">
                  <Icon size={20} strokeWidth={2} />
                </span>
              </div>
              <div className="mt-3">
                <p className="mp-kpi-value text-ink">
                  {value}
                </p>
                <p className="mp-caption mt-1.5 truncate text-slate-500" title={sub}>
                  {sub}
                </p>
              </div>
            </Panel>
          ))}
        </div>

        {/* Visualizations: Confusion Matrix, ROC Curve, Precision-Recall Curve */}
        <div className="mt-5 grid gap-5 lg:grid-cols-3">
          <ConfusionMatrixCard perf={perf} />

          <MetricCurveCard
            title="Validation ROC Curve"
            badge={`AUC = ${fmt(m.rocAuc)}`}
            points={perf.rocCurve}
            xLabel="False Positive Rate (1 − Specificity)"
            yLabel="True Positive Rate (Sensitivity)"
            legendPrimary={`${perf.shortLabel} Fusion (AUC = ${fmt(m.rocAuc)})`}
            legendBaseline="Chance (0.5000)"
            baselineType="diagonal"
            footerText={`Selected fusion outer-validation ROC · n = ${perf.nValidation}`}
            gradientId={`roc-grad-${perf.task}`}
          />

          <MetricCurveCard
            title="Precision-Recall Curve"
            badge={`AP = ${fmt(m.prAuc)}`}
            points={perf.prCurve}
            xLabel={`Recall (${perf.class1Label})`}
            yLabel={`Precision (${perf.class1Label})`}
            legendPrimary={`${perf.shortLabel} Fusion (AP = ${fmt(m.prAuc)})`}
            legendBaseline={`Pos. rate (${posPrevalence.toFixed(2)})`}
            baselineType="horizontal"
            baselineY={posPrevalence}
            footerText={`Class 1 positive prevalence: ${pct(posPrevalence)} (${perf.class1Count}/${perf.nValidation})`}
            gradientId={`pr-grad-${perf.task}`}
          />
        </div>

        {/* Model Comparison Table */}
        <ComparisonTableCard shortLabel={perf.shortLabel} rows={perf.comparison} />

        {/* Task-specific Evaluation Caveat Callout */}
        {isImbalanced && (
          <div className="mp-description mt-4 flex items-start gap-3 rounded-2xl border border-amber-300/80 bg-amber-50/90 px-4 py-3 text-amber-950 shadow-sm">
            <AlertCircle size={18} className="mt-0.5 shrink-0 text-amber-600" />
            <div>
              <span className="font-semibold">Class Imbalance Note (Task 5): </span>
              {perf.caveat}
            </div>
          </div>
        )}
      </div>
    </Section>
  )
}
