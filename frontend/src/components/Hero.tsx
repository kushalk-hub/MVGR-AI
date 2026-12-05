import { motion } from 'framer-motion'
import { ArrowRight, PlayCircle, Sparkles } from 'lucide-react'
import GraphVisual from './GraphVisual'
import StatsCards from './StatsCards'

const item = { hidden: { opacity: 0, y: 24 }, show: { opacity: 1, y: 0, transition: { duration: .6 } } }

export default function Hero() {
  return (
    <section id="home" className="relative z-10 mt-10 grid items-center gap-6 lg:mt-12 lg:grid-cols-[1.12fr_.88fr]">
      <motion.div initial="hidden" animate="show" variants={{ show: { transition: { staggerChildren: .12 } } }}>
        <motion.span variants={item} className="inline-flex items-center gap-2.5 rounded-full bg-lilac/80 px-5 py-2.5 font-semibold"><Sparkles size={20} className="text-pink-500" />AI Research Platform</motion.span>
        <motion.h1 variants={item} className="mt-6 text-[44px] font-extrabold leading-[1.03] tracking-[-0.04em] sm:text-6xl xl:text-[74px]">Multi-View <span className="bg-gradient-to-r from-deep to-purple bg-clip-text text-transparent">Graph</span><br />Representation Learning</motion.h1>
        <motion.h2 variants={item} className="mt-5 text-xl font-bold sm:text-[27px]">Beyond Text Detection. Into Graph Intelligence.</motion.h2>
        <motion.p variants={item} className="mt-3 max-w-[640px] text-lg leading-relaxed text-slate-500 sm:text-xl">An evidence-first AI research platform for analyzing AI-generated, human-written and paraphrased text using multi-view graph learning.</motion.p>
        <motion.div variants={item} className="mt-8 flex flex-wrap gap-4">
          <motion.a whileHover={{ scale: 1.04, y: -2 }} whileTap={{ scale: .97 }} href="#/dashboard" className="inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-deep to-violet px-10 py-4 text-[17px] font-semibold text-white shadow-xl shadow-violet/35">Try MVGR-AI <ArrowRight size={19} /></motion.a>
          <motion.a whileHover={{ scale: 1.04, y: -2 }} whileTap={{ scale: .97 }} href="#research" className="inline-flex items-center gap-2.5 rounded-full border-2 border-white/80 bg-white/70 px-7 py-4 text-[17px] font-semibold shadow-md backdrop-blur"><PlayCircle size={28} className="text-violet" />Explore Research</motion.a>
        </motion.div>
        <StatsCards />
      </motion.div>
      <GraphVisual />
    </section>
  )
}
