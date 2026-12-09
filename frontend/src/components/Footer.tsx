import { useState } from 'react'
import { ArrowUp, Check, Copy } from 'lucide-react'
import { Logo } from './Navbar'
import { BIBTEX_REFERENCE } from '../data/research'

export default function Footer() {
  const [copied, setCopied] = useState(false)

  const copyBibtex = () => {
    navigator.clipboard.writeText(BIBTEX_REFERENCE)
    setCopied(true)
    setTimeout(() => setCopied(false), 2200)
  }

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <footer className="relative mx-auto mt-16 max-w-[1540px] overflow-hidden rounded-[32px] border border-white/80 bg-white/70 px-6 py-12 shadow-[0_20px_50px_rgba(124,58,237,0.06)] backdrop-blur-2xl sm:px-10 lg:px-14 dark:border-purple-900/40 dark:bg-[#120D24]/85 dark:shadow-[0_20px_50px_rgba(0,0,0,0.4)]">
      <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr_1fr] pb-10 border-b border-lilac/40 dark:border-purple-900/40">
        {/* Col 1: Brand & Mission */}
        <div className="space-y-4">
          <div className="flex items-center gap-3">
            <Logo />
            <div>
              <span className="text-xl font-extrabold tracking-tight text-ink dark:text-purple-50">
                MVGR<span className="text-violet">-AI</span>
              </span>
              <p className="text-xs font-semibold text-slate-400 dark:text-purple-300/60">
                Multi-View Graph Representation Learning
              </p>
            </div>
          </div>

          <p className="max-w-md text-sm text-slate-600 leading-relaxed dark:text-purple-200/80">
            An evidence-first research platform combining deterministic linguistic features with lexical co-occurrence and syntactic dependency graph neural networks.
          </p>

          <div className="flex items-center gap-3 text-xs font-semibold text-slate-500 dark:text-purple-300/70">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-lilac/70 text-deep px-3 py-1 dark:bg-purple-950/70 dark:text-purple-300">
              <span className="h-2 w-2 rounded-full bg-violet" />
              Strict Validation Protocol
            </span>
            <span>Deterministic + GNN v1 / v2 Fusion</span>
          </div>
        </div>

        {/* Col 2: Navigation Links */}
        <div>
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-4 dark:text-purple-400/80">
            Navigation & Resources
          </h4>
          <ul className="space-y-2.5 text-sm font-semibold text-slate-700 dark:text-purple-200">
            <li>
              <a href="#home" className="hover:text-deep transition-colors dark:hover:text-white">
                Home Overview
              </a>
            </li>
            <li>
              <a href="#how-it-works" className="hover:text-deep transition-colors flex items-center gap-1.5 dark:hover:text-white">
                <span className="h-1.5 w-1.5 rounded-full bg-violet" />
                Model Architecture
              </a>
            </li>
            <li>
              <a href="#features" className="hover:text-deep transition-colors dark:hover:text-white">
                Platform Capabilities
              </a>
            </li>
            <li>
              <a href="#research" className="hover:text-deep transition-colors dark:hover:text-white">
                Two-Branch Framework
              </a>
            </li>
            <li>
              <a href="#dataset" className="hover:text-deep transition-colors dark:hover:text-white">
                Dataset Explorer
              </a>
            </li>
            <li>
              <a href="#performance" className="hover:text-deep transition-colors dark:hover:text-white">
                Outer Validation Results
              </a>
            </li>
            <li>
              <a href="#/dashboard" className="text-deep font-bold hover:text-violet transition-colors dark:text-purple-300 dark:hover:text-white">
                Launch Workspace →
              </a>
            </li>
          </ul>
        </div>

        {/* Col 3: Research Citation Helper */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 dark:text-purple-400/80">
              Cite This Research
            </h4>
            <button
              onClick={copyBibtex}
              className="inline-flex items-center gap-1 rounded-lg bg-lilac/60 px-2.5 py-1 text-xs font-bold text-deep hover:bg-lilac transition dark:bg-purple-900/60 dark:text-purple-200 dark:hover:bg-purple-800/60"
            >
              {copied ? <Check size={13} className="text-emerald-600 dark:text-emerald-400" /> : <Copy size={13} />}
              <span>{copied ? 'Copied BibTeX!' : 'Copy Citation'}</span>
            </button>
          </div>
          <pre className="overflow-x-auto rounded-xl bg-slate-900 p-3 text-[11px] font-mono leading-relaxed text-purple-200 selection:bg-purple-700 dark:bg-[#07050E] dark:border dark:border-purple-900/40">
            {BIBTEX_REFERENCE}
          </pre>
          <p className="mt-2 text-[11px] text-slate-400 dark:text-purple-400/60">
            Draft citation placeholder for the MVGR-AI outer-validation study.
          </p>
        </div>
      </div>

      {/* Bottom Bar */}
      <div className="mt-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500 dark:text-purple-400/70">
        <div>
          © 2026 MVGR-AI Research Initiative. Built for empirical transparency.
        </div>

        <div className="flex items-center gap-4">
          <a href="#/dashboard" className="font-semibold text-deep hover:underline dark:text-purple-300">
            Platform Workstation
          </a>
          <span>·</span>
          <button
            onClick={scrollToTop}
            className="flex items-center gap-1 font-semibold text-slate-700 hover:text-deep transition dark:text-purple-200 dark:hover:text-white"
          >
            <span>Back to Top</span>
            <ArrowUp size={13} />
          </button>
        </div>
      </div>
    </footer>
  )
}
