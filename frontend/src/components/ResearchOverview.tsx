import { motion } from 'framer-motion'
import { Boxes, FileText, FlaskConical, Layers, Network, ShieldCheck, FileSearch } from 'lucide-react'
import { useContext } from 'react'
import Section, { Embedded, IconBox, Panel, PanelTitle } from './Section'
import { RESEARCH_OVERVIEW_COPY } from '../data/research'
import { HERO_VIEW_BADGES } from '../data/architecture'

const ICONS = {
  'dataset-sources': Boxes,
  'deterministic-branch': Layers,
  'graph-gnn': Network,
  'strict-fusion': ShieldCheck,
} as const

const chip = 'absolute flex items-center gap-2.5 rounded-2xl border border-white/70 bg-white/80 px-4 py-2.5 shadow-lg backdrop-blur-xl'
export default function ResearchOverview() {
  const emb = useContext(Embedded)
  const [lexical, syntactic, deterministic] = HERO_VIEW_BADGES
  return (
    <Section id="research" badge={RESEARCH_OVERVIEW_COPY.badge} title={RESEARCH_OVERVIEW_COPY.title} text={RESEARCH_OVERVIEW_COPY.summary} note={RESEARCH_OVERVIEW_COPY.protocolSummary}>
      <div className="grid items-center gap-8 lg:grid-cols-2">
        {emb ? <p className="text-lg text-slate-500">{RESEARCH_OVERVIEW_COPY.summary}</p> : <div />}
        <div className={`relative mx-auto h-[360px] w-full max-w-[520px] ${emb ? '' : '-mt-52 max-lg:mt-0'}`}>
          <div className="absolute left-1/2 top-[48%] h-[300px] w-[300px] -translate-x-1/2 -translate-y-1/2 rounded-full border border-purple/50 sm:h-[340px] sm:w-[340px]" />
          <motion.div animate={{ y: [0, -8, 0] }} transition={{ duration: 5, repeat: Infinity }} className="absolute left-1/2 top-[48%] grid h-28 w-28 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-3xl bg-gradient-to-br from-purple to-deep text-white shadow-2xl shadow-violet/40"><Network size={52} /></motion.div>
          <div className={`${chip} left-[18%] top-0`}><Network className="text-violet" /><div className="text-sm leading-tight"><b>{syntactic.title}</b><br /><span className="text-slate-500">{syntactic.subtitle}</span></div></div>
          <div className={`${chip} bottom-4 left-0`}><FileText className="text-violet" /><div className="text-sm leading-tight"><b>{lexical.title}</b><br /><span className="text-slate-500">{lexical.subtitle}</span></div></div>
          <div className={`${chip} bottom-4 right-0`}><Layers className="text-violet" /><div className="text-sm leading-tight"><b>{deterministic.title}</b><br /><span className="text-slate-500">{deterministic.subtitle}</span></div></div>
        </div>
      </div>
      <h3 className="mb-4 mt-4 text-2xl font-bold">Research Methodology &amp; Protocol</h3>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {RESEARCH_OVERVIEW_COPY.contributions.map(({ id, title, detail }) => {
          const I = ICONS[id as keyof typeof ICONS] ?? FlaskConical
          return (
            <motion.div key={id} whileHover={{ y: -5 }}>
              <Panel className="flex h-full flex-col items-center gap-2.5 text-center">
                <span className="text-violet"><I size={34} strokeWidth={1.7} /></span>
                <p className="font-semibold">{title}</p>
                <p className="text-xs leading-relaxed text-slate-500">{detail}</p>
              </Panel>
            </motion.div>
          )
        })}
      </div>
      <span className="hidden"><IconBox><FileSearch /></IconBox><PanelTitle>.</PanelTitle></span>
    </Section>
  )
}
