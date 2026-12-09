import { motion } from 'framer-motion'
import { BarChart3, Layers, Network } from 'lucide-react'
import { LANDING_STATS } from '../data/research'

const ICONS = {
  records: Layers,
  views: Network,
  'val-f1': BarChart3,
} as const

export default function StatsCards() {
  return (
    <div className="mt-9 flex flex-wrap gap-4">
      {LANDING_STATS.map(({ id, value, label }, i) => {
        const Icon = ICONS[id as keyof typeof ICONS] ?? Layers
        return (
          <motion.div key={id} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: .6 + i * .1 }} whileHover={{ y: -3 }}
            className="flex items-center gap-3.5 rounded-2xl border border-white/60 bg-white/55 px-5 py-3.5 shadow-sm backdrop-blur-md">
            <Icon size={36} strokeWidth={1.7} className="text-violet" />
            <div className="leading-tight"><p className="text-2xl font-bold">{value}</p><p className="text-[15px] text-slate-500">{label}</p></div>
          </motion.div>
        )
      })}
    </div>
  )
}
