import { ArrowDown, Brain, ClipboardList, FileText, Layers, Network, ScanText, Type, Cpu } from 'lucide-react'
import type { ReactNode } from 'react'
import Section, { Panel, PanelTitle } from './Section'
import { ARCHITECTURE_WORKFLOW_STEPS, DETERMINISTIC_FAMILIES, GNN_V2_CONFIG, GRAPH_VIEWS } from '../data/architecture'

const pill = (icon: ReactNode, t: string) => <div key={t} className="flex items-center justify-center gap-2 rounded-2xl border border-white/80 bg-white/80 px-6 py-3 font-semibold shadow-md"><span className="text-violet">{icon}</span>{t}</div>
const arrow = <ArrowDown className="mx-auto my-1.5 text-violet" size={18} />

export default function ModelArchitecture() {
  return (
    <Section id="how-it-works" badge="Model Architecture" title="Inside the Intelligence Engine."
      text="A two-branch framework combining deterministic linguistic features (Stylometry, Writeprints, GLTR, evidence-only Watermark) with a two-view graph branch (Lexical co-occurrence and Syntactic dependency via GNN v1 / GNN v2) through task-specific fusion."
      note={`GNN v2 validation config: ${GNN_V2_CONFIG.architecture}, hidden=${GNN_V2_CONFIG.hiddenSize}, ${GNN_V2_CONFIG.layers} layers, dropout=${GNN_V2_CONFIG.dropout}, residual + LayerNorm, ${GNN_V2_CONFIG.embeddingSource} (${GNN_V2_CONFIG.embeddingDim}d).`}>
      <div className="grid gap-6 lg:grid-cols-[1.1fr_.9fr]">
        <div className="mx-auto w-full max-w-md">
          {pill(<Type size={20} />, 'Text Input')}
          {arrow}
          {pill(<FileText size={20} />, 'Tokenization & Feature Extraction')}
          {arrow}
          <div className="grid grid-cols-2 gap-2 rounded-2xl border border-white/80 bg-white/60 p-2 text-center text-xs font-semibold">
            <div className="rounded-xl bg-white/80 p-2.5">
              <ScanText className="mx-auto mb-1 text-violet" size={20} />
              <div>Deterministic Branch</div>
              <div className="mt-1 font-normal text-slate-500">
                {DETERMINISTIC_FAMILIES.map(f => f.name).join(' → ')}
              </div>
            </div>
            <div className="rounded-xl bg-white/80 p-2.5">
              <Network className="mx-auto mb-1 text-violet" size={20} />
              <div>Graph Branch (2 Views)</div>
              <div className="mt-1 font-normal text-slate-500">
                {GRAPH_VIEWS.map(v => v.title.split(' ')[0]).join(' + ')} → GNN v1 / v2
              </div>
            </div>
          </div>
          {arrow}
          {pill(<Layers size={20} />, 'Deterministic + Graph Representations')}
          {arrow}
          {pill(<Brain size={20} />, 'Task-Specific Fusion Model')}
          {arrow}
          {pill(<Cpu size={20} />, 'Task-Scoped Classification')}
          {arrow}
          {pill(<ClipboardList size={20} />, 'Evidence & Limitations Report')}
        </div>
        <Panel><PanelTitle>Workflow Overview</PanelTitle>
          <ol className="space-y-4">{ARCHITECTURE_WORKFLOW_STEPS.map(([t, d], i) => <li key={t} className="flex gap-4"><span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-lilac font-bold text-violet">{i + 1}</span><div><p className="font-bold">{t}</p><p className="text-sm text-slate-500">{d}</p></div></li>)}</ol></Panel>
      </div>
    </Section>
  )
}
