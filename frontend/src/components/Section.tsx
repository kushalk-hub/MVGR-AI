import { createContext, useContext, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import { Sparkles } from 'lucide-react'

export const Embedded = createContext(false)
export const Panel = ({ children, className = '' }: { children: ReactNode; className?: string }) => (
  <div className={`rounded-3xl border border-white/70 bg-white/70 p-5 shadow-[0_12px_30px_rgba(147,51,234,.10)] backdrop-blur-xl ${className}`}>{children}</div>
)
export const PanelTitle = ({ children }: { children: ReactNode }) => <h3 className="mb-4 text-lg font-bold">{children}</h3>
export const IconBox = ({ children }: { children: ReactNode }) => <span className="grid h-14 w-14 shrink-0 place-items-center rounded-2xl bg-lilac text-violet">{children}</span>

interface Props { id: string; badge: string; title: string; text: string; note?: string; actionButton?: ReactNode; children: ReactNode }
export default function Section({ id, badge, title, text, note, actionButton, children }: Props) {
  if (useContext(Embedded)) return <div id={id}>{actionButton && <div className="mb-4">{actionButton}</div>}{children}{note && <p className="mt-6 text-sm italic text-slate-500">{note}</p>}</div>
  return (
    <motion.section id={id} initial={{ opacity: 0, y: 40 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: '-80px' }} transition={{ duration: .7 }}
      className="relative mx-auto mt-6 max-w-[1600px] scroll-mt-4 overflow-hidden rounded-[28px] border border-white/70 px-5 py-10 shadow-[0_20px_60px_rgba(147,51,234,.15)] sm:rounded-[40px] sm:px-10 lg:px-[6%]">
      <img src="/images/mvgr-background.png" alt="" aria-hidden className="pointer-events-none absolute inset-0 h-full w-full object-cover" />
      <div className="relative z-10">
        <span className="inline-flex items-center gap-2 rounded-full bg-lilac/80 px-4 py-2 text-sm font-semibold"><Sparkles size={16} className="text-pink-500" />{badge}</span>
        <h2 className="mt-4 text-3xl font-extrabold tracking-tight sm:text-5xl">{title}</h2>
        <p className="mt-3 max-w-3xl text-lg text-slate-500">{text}</p>
        {actionButton && <div className="mt-4">{actionButton}</div>}
        <div className="mt-8">{children}</div>
        {note && <p className="mt-6 text-sm italic text-slate-500">{note}</p>}
      </div>
    </motion.section>
  )
}
