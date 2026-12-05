import { BarChart3, BookOpen, Clock, Database, FileText, Home, Layers, Network, Settings, Workflow } from 'lucide-react'
import { Logo } from '../Navbar'

export type View = 'overview' | 'analyze' | 'history' | 'evidence' | 'report' | 'graph' | 'dataset' | 'model' | 'arch' | 'settings' | 'docs'
export const NAV: [View, string, typeof Home][] = [['overview', 'Overview', Home], ['analyze', 'Analyze Text', FileText], ['history', 'Analysis History', Clock], ['evidence', 'Evidence Explorer', Layers], ['graph', 'Graph Explorer', Network], ['dataset', 'Dataset Explorer', Database], ['model', 'Model Performance', BarChart3], ['arch', 'Architecture', Workflow]]
const BOTTOM: [View, string, typeof Home][] = [['settings', 'Settings', Settings], ['docs', 'Documentation', BookOpen]]

export default function Sidebar({ view, setView }: { view: View; setView: (v: View) => void }) {
  const on = (id: View) => view === id || (id === 'evidence' && view === 'report')
  const item = ([id, l, I]: [View, string, typeof Home]) => (
    <button key={id} onClick={() => setView(id)} className={`flex w-full items-center gap-4 rounded-2xl px-4 py-3 text-left text-[17px] font-medium transition hover:bg-lilac/70 ${on(id) ? 'bg-lilac font-bold text-deep' : ''}`}><I size={24} strokeWidth={1.8} className="text-violet" />{l}</button>)
  return (
    <div className="flex h-full flex-col">
      <a href="#/" className="flex items-center gap-2.5 px-3 text-[28px] font-extrabold tracking-tight"><Logo />MVGR-AI</a>
      <p className="mb-4 mt-2 border-b border-lilac px-3 pb-4 text-[14px] font-medium leading-snug">Multi-View Graph Representation for AI Text Analysis</p>
      <nav className="space-y-1">{NAV.map(item)}</nav>
      <div className="my-6 border-t border-lilac" />
      <nav className="space-y-1">{BOTTOM.map(item)}</nav>
    </div>
  )
}
