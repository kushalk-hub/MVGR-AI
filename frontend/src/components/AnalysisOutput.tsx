import { motion } from 'framer-motion'
import { ArrowRight, CheckCircle2, Fingerprint, Network, ScanText, ShieldCheck } from 'lucide-react'
import { useContext } from 'react'
import Section, { Embedded, Panel, PanelTitle } from './Section'
import { GRAPH_VIEWS, SCHEMA_PREVIEW_EXAMPLE } from '../data/architecture'

const CARD_ICONS = [ScanText, Network, Fingerprint, ShieldCheck]
const nodes = Array.from({ length: 26 }, (_, i) => [30 + ((i * 53) % 240), 20 + ((i * 37) % 120)])

export default function AnalysisOutput() {
  const emb = useContext(Embedded)
  const [lexical, syntactic] = GRAPH_VIEWS
  return (
    <Section id="about" badge="Analysis Output" title="From Text to Explainable Evidence." text="An evidence-first report schema that surfaces task-scoped classification, lexical/syntactic graph structure, and explicit status for fingerprint and watermark checks."
      note="Schema preview only: run an analysis in the dashboard to obtain live backend predictions and token graphs.">
      <div className="grid gap-4 lg:grid-cols-[.8fr_1.2fr]">
        <Panel><PanelTitle>Sample Corpus Record</PanelTitle><p className="italic text-slate-600">“{SCHEMA_PREVIEW_EXAMPLE.sampleText}”</p></Panel>
        <Panel><PanelTitle>Report Schema (Honest Status Layout)</PanelTitle><div className="grid gap-3 sm:grid-cols-4">{SCHEMA_PREVIEW_EXAMPLE.cards.map(({ title, detail }, idx) => { const I = CARD_ICONS[idx] ?? ScanText; return <div key={title} className="rounded-2xl bg-white/80 p-3 text-center text-sm shadow-sm"><I className="mx-auto mb-1 text-violet" /><b>{title}</b><p className="text-xs text-slate-500">{detail}</p></div> })}</div></Panel>
        <Panel><PanelTitle>Two-View Corpus Graph Scale ({lexical.corpusNodes.toLocaleString()} / {syntactic.corpusNodes.toLocaleString()} nodes)</PanelTitle>
          <svg viewBox="0 0 300 160" className="w-full">{nodes.map(([x, y], i) => nodes.slice(i + 1, i + 3).map(([a, b], k) => <line key={`${i}${k}`} x1={x} y1={y} x2={a} y2={b} stroke="#C084FC" strokeOpacity=".5" />))}
            {nodes.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={4 + (i % 3) * 2} fill={['#7C3AED', '#C084FC', '#F0ABFC'][i % 3]} />)}</svg></Panel>
        <Panel><PanelTitle>Evidence Summary</PanelTitle><ul className="space-y-3">{SCHEMA_PREVIEW_EXAMPLE.evidencePoints.map(e => <li key={e} className="flex items-center gap-3"><CheckCircle2 className="shrink-0 text-violet" size={20} />{e}</li>)}</ul></Panel>
      </div>
      <div className={`mt-8 text-center ${emb ? 'hidden' : ''}`}><motion.a whileHover={{ scale: 1.05 }} href="#/dashboard" className="inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-deep to-violet px-12 py-4 font-semibold text-white shadow-xl shadow-violet/35">Try MVGR-AI <ArrowRight size={19} /></motion.a></div>
    </Section>
  )
}
