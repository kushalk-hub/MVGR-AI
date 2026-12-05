import { motion } from 'framer-motion'
import { ArrowRight, BarChart3, FileText, Layers, Network } from 'lucide-react'

const items = [
  { icon: FileText, title: 'AI Text Analysis', text: 'Detect AI-generated text with evidence.' },
  { icon: Layers, title: 'Paraphrase Detection', text: 'Identify paraphrased content and relations.' },
  { icon: Network, title: 'Graph Intelligence', text: 'Multi-view graph analysis and insights.' },
  { icon: BarChart3, title: 'Research Analytics', text: 'Transparent, explainable and reproducible results.' },
]
export default function FeatureCards() {
  return (
    <section id="features" className="relative z-10 mt-10 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {items.map(({ icon: Icon, title, text }, i) => (
        <motion.a href="#features" key={title} initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * .1, duration: .5 }}
          whileHover={{ y: -6, boxShadow: '0 22px 46px rgba(147,51,234,.22)' }}
          className="rounded-[26px] border border-lilac/80 bg-white/70 p-6 shadow-[0_12px_30px_rgba(147,51,234,.10)] backdrop-blur-xl">
          <span className="grid h-16 w-16 place-items-center rounded-2xl bg-lilac text-violet"><Icon size={32} strokeWidth={1.8} /></span>
          <h3 className="mt-4 text-2xl font-bold tracking-tight">{title}</h3>
          <div className="mt-2 flex items-center justify-between gap-3 text-[17px] leading-snug text-slate-500">
            <p>{text}</p>
            <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full border-2 border-purple/60 text-violet"><ArrowRight size={17} /></span>
          </div>
        </motion.a>
      ))}
    </section>
  )
}
