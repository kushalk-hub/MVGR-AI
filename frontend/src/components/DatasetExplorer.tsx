import { Bot, Database, FileText, Layers, User } from 'lucide-react'
import Section, { Panel, PanelTitle } from './Section'
import { DATASET_METADATA, getAuthorshipDistribution, getSourceDistribution } from '../data/dataset'

const bars = (rows: [string, number, string][]) => rows.map(([l, p, sub]) => (
  <div key={l} className="mb-2.5 flex items-center gap-3 text-sm">
    <span className="w-28 shrink-0 truncate" title={l}>{l}</span>
    <div className="h-3 flex-1 rounded bg-lilac/60"><div className="h-3 rounded bg-purple" style={{ width: `${Math.min(100, Math.max(2, p))}%` }} /></div>
    <span className="w-20 shrink-0 text-right font-mono text-xs">{sub}</span>
  </div>
))

export default function DatasetExplorer() {
  const authorship = getAuthorshipDistribution()
  const sources = getSourceDistribution()
  const top = [
    { i: FileText, l: 'Total Records', v: DATASET_METADATA.totalRecords.toLocaleString() },
    { i: Bot, l: 'AI Samples (label=1)', v: DATASET_METADATA.authorshipCounts.ai.toLocaleString() },
    { i: User, l: 'Human Samples (label=0)', v: DATASET_METADATA.authorshipCounts.human.toLocaleString() },
    { i: Layers, l: 'PADBen / BiScope', v: `${DATASET_METADATA.sourceCounts.padben.toLocaleString()} / ${DATASET_METADATA.sourceCounts.biscope.toLocaleString()}` },
  ]
  const highlights = [
    { l: 'Original text_type', v: '1,694 (spans Human & AI)' },
    { l: 'Paraphrased / Deep Para', v: '3,333 / 3,333 (+1,640 Task 2)' },
    { l: 'Independent Test Set', v: '0 (Strict Val Splits Only)' },
  ]
  const aiPct = authorship[0].percentage

  return (
    <Section id="dataset" badge="Dataset Explorer" title="The Data Behind Intelligence."
      text={`Verified ${DATASET_METADATA.totalRecords.toLocaleString()}-record PADBen & BiScope corpus (${DATASET_METADATA.fileName}, SHA-256 ${DATASET_METADATA.sha256Short}) with zero duplicate texts.`}
      note={DATASET_METADATA.nonExclusivityNote}>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{top.map(({ i: I, l, v }) => <Panel key={l} className="flex items-center gap-3 !p-4"><I className="text-violet" size={30} /><div><p className="text-xs text-slate-500">{l}</p><p className="text-xl font-bold">{v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 md:grid-cols-3">{highlights.map(s => <Panel key={s.l} className="flex items-center gap-3 !p-4"><Database className="text-violet" size={28} /><div><p className="text-xs text-slate-500">{s.l}</p><p className="text-lg font-bold">{s.v}</p></div></Panel>)}</div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Panel><PanelTitle>Authorship &amp; Sources</PanelTitle><div className="flex items-center gap-5">
          <div className="grid h-32 w-32 shrink-0 place-items-center rounded-full" style={{ background: `conic-gradient(#7C3AED 0 ${aiPct}%, #C084FC ${aiPct}% 100%)` }}>
            <div className="grid h-20 w-20 place-items-center rounded-full bg-white text-center text-sm font-bold leading-tight">{DATASET_METADATA.totalRecords.toLocaleString()}<br /><span className="text-[10px] font-normal text-slate-500">Records</span></div>
          </div>
          <ul className="space-y-1.5 text-sm">
            {authorship.map(a => <li key={a.label} className="flex items-center gap-2"><i className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: a.color }} />{a.label.replace(' (label=1)', '').replace(' (label=0)', '')}: {a.count.toLocaleString()} ({a.percentage}%)</li>)}
            {sources.map(s => <li key={s.label} className="flex items-center gap-2 text-xs text-slate-500"><i className="h-2 w-2 shrink-0 rounded-full bg-purple/60" />{s.label}: {s.count.toLocaleString()} ({s.percentage}%)</li>)}
          </ul>
        </div></Panel>
        <Panel><PanelTitle>Strict Task Splits (Train / Val)</PanelTitle>
          {bars(DATASET_METADATA.taskSplits.map(t => [
            t.taskId === 'biscope_ai_only' ? 'BiScope AI' : t.taskId.toUpperCase(),
            Math.round((t.train / t.cohortTotal) * 100),
            `${t.train.toLocaleString()} / ${t.validation.toLocaleString()}`,
          ]))}
          <p className="mt-2 text-xs text-slate-500">All 4 task splits have Test = 0 (strict connected-component validation only).</p>
        </Panel>
        <Panel><PanelTitle>Text Type Breakdown</PanelTitle>
          {bars(DATASET_METADATA.textTypeCounts.map(t => [
            t.label,
            t.percentage,
            `${t.count.toLocaleString()} (${t.percentage}%)`,
          ]))}
          <p className="mt-2 text-xs text-slate-500">Spans Human &amp; AI labels; not mutually exclusive classes.</p>
        </Panel>
      </div>
      <Panel className="mt-4 overflow-x-auto"><PanelTitle>Dataset Preview (Actual {DATASET_METADATA.fileName} Records)</PanelTitle>
        <table className="w-full min-w-[640px] text-left text-sm"><thead><tr className="bg-lilac/50"><th className="p-2.5">#</th><th>Text (Truncated)</th><th>Authorship · Type</th><th>Source (Task)</th></tr></thead>
          <tbody>{DATASET_METADATA.previewRecords.map(r => <tr key={r.sampleId} className="border-t border-lilac/60"><td className="p-2.5">{r.index}</td><td title={r.sampleId}>{r.textPreview}</td><td className={`font-semibold ${r.authorshipLabel === 'AI' ? 'text-violet' : 'text-emerald-600'}`}>● {r.authorshipLabel} · {r.textType}</td><td>{r.sourceDataset} ({r.sourceTask})</td></tr>)}</tbody></table></Panel>
    </Section>
  )
}
