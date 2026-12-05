import { motion } from 'framer-motion'
import { BarChart3, Layers, Network } from 'lucide-react'

// Visual reference placeholders — not verified live statistics.
const stats = [
  { icon: Layers, value: '10K+', label: 'Text Analyses' },
  { icon: Network, value: '3', label: 'Graph Views' },
  { icon: BarChart3, value: '95%+', label: 'Research Accuracy' },
]
export default function StatsCards() {
  return (
    <div className="mt-9 flex flex-wrap gap-4">
      {stats.map(({ icon: Icon, value, label }, i) => (
        <motion.div key={label} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: .6 + i * .1 }} whileHover={{ y: -3 }}
          className="flex items-center gap-3.5 rounded-2xl border border-white/60 bg-white/55 px-5 py-3.5 shadow-sm backdrop-blur-md">
          <Icon size={36} strokeWidth={1.7} className="text-violet" />
          <div className="leading-tight"><p className="text-2xl font-bold">{value}</p><p className="text-[15px] text-slate-500">{label}</p></div>
        </motion.div>
      ))}
    </div>
  )
}
