import type { ReactNode } from 'react'
import { motion } from 'framer-motion'

interface Props { icon: ReactNode; title: string; subtitle: string; className?: string; delay?: number }

export default function FloatingViewCard({ icon, title, subtitle, className = '', delay = 0 }: Props) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: .9 }} animate={{ opacity: 1, scale: 1, y: [0, -9, 0] }}
      transition={{ opacity: { delay: .5 + delay }, scale: { delay: .5 + delay }, y: { duration: 5 + delay, repeat: Infinity, ease: 'easeInOut', delay } }}
      className={`absolute z-20 flex items-center gap-3 rounded-2xl border border-white/70 bg-white/75 px-4 py-3 shadow-[0_12px_32px_rgba(147,51,234,.14)] backdrop-blur-xl ${className}`}>
      <span className="text-violet">{icon}</span>
      <div className="leading-tight"><p className="text-[15px] font-bold">{title}</p><p className="text-[13px] text-slate-500">{subtitle}</p></div>
    </motion.div>
  )
}
