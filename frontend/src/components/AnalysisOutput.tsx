import { motion } from 'framer-motion'
import { ArrowRight, CheckCircle2, Fingerprint, Network, ScanText, ShieldCheck } from 'lucide-react'
import { useContext } from 'react'
import Section, { Embedded, Panel, PanelTitle } from './Section'

const cards = [{ i: ScanText, t: 'Classification', d: 'AI-generated (Confidence: 0.953)' }, { i: Network, t: 'Graph Analysis', d: '1,248 nodes 3,827 edges' }, { i: Fingerprint, t: 'Fingerprint', d: 'Similarity: 0.871 (Top match)' }, { i: ShieldCheck, t: 'Watermark', d: 'Not detected' }]
const evidence = ['High similarity to AI-generated patterns', 'Consistent graph structural characteristics', 'Matched fingerprint with high confidence', 'No watermark detected']
const nodes = Array.from({ length: 26 }, (_, i) => [30 + ((i * 53) % 240), 20 + ((i * 37) % 120)])

export default function AnalysisOutput() {
  const emb = useContext(Embedded)
  return (
    <Section id="about" badge="Analysis Output" title="From Text to Explainable Evidence." text="A transparent and interpretable analysis report that provides classification, graph insights, fingerprint similarity and watermark detection."
      note="The report above is an example layout only; it is not a real analysis result.">
      <div className="grid gap-4 lg:grid-cols-[.8fr_1.2fr]">
        <Panel><PanelTitle>Sample Input</PanelTitle><p className="italic text-slate-600">“The rapid development of large language models has significantly changed the landscape of natural language processing.”</p></Panel>
        <Panel><PanelTitle>Analysis Report (Example)</PanelTitle><div className="grid gap-3 sm:grid-cols-4">{cards.map(({ i: I, t, d }) => <div key={t} className="rounded-2xl bg-white/80 p-3 text-center text-sm shadow-sm"><I className="mx-auto mb-1 text-violet" /><b>{t}</b><p className="text-xs text-slate-500">{d}</p></div>)}</div></Panel>
        <Panel><PanelTitle>Graph Visualization (Excerpt)</PanelTitle>
          <svg viewBox="0 0 300 160" className="w-full">{nodes.map(([x, y], i) => nodes.slice(i + 1, i + 3).map(([a, b], k) => <line key={`${i}${k}`} x1={x} y1={y} x2={a} y2={b} stroke="#C084FC" strokeOpacity=".5" />))}
            {nodes.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={4 + (i % 3) * 2} fill={['#7C3AED', '#C084FC', '#F0ABFC'][i % 3]} />)}</svg></Panel>
        <Panel><PanelTitle>Evidence Summary</PanelTitle><ul className="space-y-3">{evidence.map(e => <li key={e} className="flex items-center gap-3"><CheckCircle2 className="text-violet" size={20} />{e}</li>)}</ul></Panel>
      </div>
      <div className={`mt-8 text-center ${emb ? 'hidden' : ''}`}><motion.a whileHover={{ scale: 1.05 }} href="#/dashboard" className="inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-deep to-violet px-12 py-4 font-semibold text-white shadow-xl shadow-violet/35">Try MVGR-AI <ArrowRight size={19} /></motion.a></div>
    </Section>
  )
}
