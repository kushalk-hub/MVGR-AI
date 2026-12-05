import { motion } from 'framer-motion'
import Navbar from '../components/Navbar'
import Hero from '../components/Hero'
import FeatureCards from '../components/FeatureCards'
import ResearchOverview from '../components/ResearchOverview'
import DatasetExplorer from '../components/DatasetExplorer'
import ModelArchitecture from '../components/ModelArchitecture'
import ModelPerformance from '../components/ModelPerformance'
import AnalysisOutput from '../components/AnalysisOutput'

export default function LandingPage() {
  return (
    <main className="min-h-screen bg-lavender p-2.5 sm:p-4">
      <div className="relative mx-auto max-w-[1600px] overflow-hidden rounded-[28px] border border-white/70 px-5 pb-10 pt-6 shadow-[0_20px_60px_rgba(147,51,234,.15)] sm:rounded-[40px] sm:px-10 lg:px-[6%]">
        <motion.img src="/images/mvgr-background.png" alt="" aria-hidden draggable={false}
          animate={{ scale: [1.04, 1.1, 1.04], x: [0, -14, 0] }} transition={{ duration: 18, repeat: Infinity, ease: 'easeInOut' }}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover object-[60%_center]" />
        <Navbar />
        <Hero />
        <FeatureCards />
      </div>
      <ResearchOverview />
      <DatasetExplorer />
      <ModelArchitecture />
      <ModelPerformance />
      <AnalysisOutput />
    </main>
  )
}
