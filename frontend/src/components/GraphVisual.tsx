import { motion } from 'framer-motion'
import { FileText, Layers, Network } from 'lucide-react'
import FloatingViewCard from './FloatingViewCard'
import { HERO_VIEW_BADGES } from '../data/architecture'

export default function GraphVisual() {
  const [lexical, syntactic, deterministic] = HERO_VIEW_BADGES
  return (
    <div className="relative h-[380px] sm:h-[480px] lg:h-[600px]">
      <motion.img src="/images/molecular-graph.png" alt="Molecular graph structure" draggable={false}
        initial={{ opacity: 0, scale: .92 }} animate={{ opacity: 1, scale: 1, y: [0, -14, 0] }}
        transition={{ opacity: { duration: 1 }, scale: { duration: 1 }, y: { duration: 7, repeat: Infinity, ease: 'easeInOut' } }}
        className="absolute left-1/2 top-[46%] w-[115%] max-w-none -translate-x-1/2 -translate-y-1/2 select-none drop-shadow-[0_30px_60px_rgba(147,51,234,.35)]  lg:left-[52%] lg:w-[118%]" />
      <FloatingViewCard delay={0} className="left-[2%] top-[2%] lg:left-[-4%]" icon={<FileText size={32} />} title={lexical.title} subtitle={lexical.subtitle} />
      <FloatingViewCard delay={.8} className="right-0 top-[-2%] lg:right-[-6%]" icon={<Network size={32} />} title={syntactic.title} subtitle={syntactic.subtitle} />
      <FloatingViewCard delay={1.6} className="bottom-[8%] left-[4%] lg:bottom-[12%] lg:left-[-2%]" icon={<Layers size={32} />} title={deterministic.title} subtitle={deterministic.subtitle} />
    </div>
  )
}
