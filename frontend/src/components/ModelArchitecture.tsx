import { ArrowDown, Brain, ClipboardList, FileText, Layers, Network, ScanText, Type, Cpu } from 'lucide-react'
import type { ReactNode } from 'react'
import Section, { Panel, PanelTitle } from './Section'

const pill = (icon: ReactNode, t: string) => <div key={t} className="flex items-center justify-center gap-2 rounded-2xl border border-white/80 bg-white/80 px-6 py-3 font-semibold shadow-md"><span className="text-violet">{icon}</span>{t}</div>
const arrow = <ArrowDown className="mx-auto my-1.5 text-violet" size={18} />
const steps = [['Text Processing', 'Tokenization, parsing and preprocessing.'], ['Feature Extraction', 'Semantic, structural and lexical features.'], ['Multi-View Graph', 'Construct three complementary views.'], ['Graph Learning', 'Learn unified graph representations.'], ['Model Prediction', 'Classify text with evidence.'], ['Analysis Report', 'Output classification and explanations.']]

export default function ModelArchitecture() {
  return (
    <Section id="how-it-works" badge="Model Architecture" title="Inside the Intelligence Engine." text="A multi-view graph learning framework that constructs semantic, structural and lexical views from text and learns unified representations.">
      <div className="grid gap-6 lg:grid-cols-[1.1fr_.9fr]">
        <div className="mx-auto w-full max-w-md">
          {pill(<Type size={20} />, 'Text Input')}{arrow}{pill(<FileText size={20} />, 'Text Processing')}{arrow}{pill(<ScanText size={20} />, 'Feature Extraction')}{arrow}{pill(<Network size={20} />, 'Multi-View Graph Construction')}{arrow}
          <div className="grid grid-cols-3 gap-2 rounded-2xl border border-white/80 bg-white/60 p-2 text-center text-sm font-semibold">{['Semantic View', 'Structural View', 'Lexical View'].map(v => <div key={v} className="rounded-xl bg-white/80 p-2.5"><Layers className="mx-auto mb-1 text-violet" size={20} />{v}</div>)}</div>
          {arrow}{pill(<Brain size={20} />, 'Graph Learning')}{arrow}{pill(<Cpu size={20} />, 'Model Prediction')}{arrow}{pill(<ClipboardList size={20} />, 'Analysis Report')}
        </div>
        <Panel><PanelTitle>Workflow Overview</PanelTitle>
          <ol className="space-y-4">{steps.map(([t, d], i) => <li key={t} className="flex gap-4"><span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-lilac font-bold text-violet">{i + 1}</span><div><p className="font-bold">{t}</p><p className="text-sm text-slate-500">{d}</p></div></li>)}</ol></Panel>
      </div>
    </Section>
  )
}
