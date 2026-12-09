import { useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { 
  Play, 
  Sparkles, 
  ArrowRight, 
  CheckCircle2, 
  Layers, 
  Network, 
  FileText, 
  Bot, 
  User, 
  Repeat, 
  SlidersHorizontal,
  ChevronRight,
  Eye,
  Info,
  HelpCircle,
  ExternalLink,
  RotateCcw
} from 'lucide-react'
import Section, { Panel } from './Section'
import { analyzeText, SAMPLES, type Result } from './dashboard/heuristics'

interface Preset {
  id: string
  label: string
  category: 'AI-generated' | 'Human-written' | 'Paraphrased'
  icon: typeof Bot
  badgeColor: string
  text: string
  description: string
}

const PRESETS: Preset[] = [
  {
    id: 'ai',
    label: 'AI-Generated Essay',
    category: 'AI-generated',
    icon: Bot,
    badgeColor: 'bg-rose-100 text-rose-700 border-rose-200 dark:bg-rose-950/60 dark:text-rose-300 dark:border-rose-900',
    text: SAMPLES[0],
    description: 'Uniform sentence lengths, formal transitions ("moreover", "furthermore"), and steady vocabulary reuse.',
  },
  {
    id: 'human',
    label: 'Human Casual Narrative',
    category: 'Human-written',
    icon: User,
    badgeColor: 'bg-emerald-100 text-emerald-700 border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-300 dark:border-emerald-900',
    text: SAMPLES[1],
    description: 'Dynamic burstiness (short exclamations mixed with longer compound clauses), contractions, and personal voice.',
  },
  {
    id: 'para',
    label: 'Academic Paraphrase',
    category: 'Paraphrased',
    icon: Repeat,
    badgeColor: 'bg-purple-100 text-purple-700 border-purple-200 dark:bg-purple-950/60 dark:text-purple-300 dark:border-purple-900',
    text: SAMPLES[2],
    description: 'Syntactically restructured content retaining core semantic entities and topic continuity across sentences.',
  },
]

const STEPS = [
  {
    step: 1,
    title: 'Select or Input Text',
    subtitle: 'Choose a realistic benchmark preset or paste your own document',
    badge: 'Step 1: Input',
  },
  {
    step: 2,
    title: 'Extract Multi-View Features',
    subtitle: 'Engine extracts lexical markers, structural rhythm, and semantic tokens',
    badge: 'Step 2: Decomposition',
  },
  {
    step: 3,
    title: 'Construct Sentence Graph',
    subtitle: 'Sentence nodes connect based on shared vocabulary and syntactic flow',
    badge: 'Step 3: Graph Topology',
  },
  {
    step: 4,
    title: 'Inspect Evidence & Decision',
    subtitle: 'Review confidence breakdown, stock-phrase hits, and graph metrics',
    badge: 'Step 4: Explainable Output',
  },
]

export default function HowItWorksDemo() {
  const [activeStep, setActiveStep] = useState(1)
  const [selectedPresetId, setSelectedPresetId] = useState('ai')
  const [customText, setCustomText] = useState(SAMPLES[0])
  const [selectedModel, setSelectedModel] = useState('multi')
  const [selectedNodeIdx, setSelectedNodeIdx] = useState<number | null>(0)
  const [hoveredNodeIdx, setHoveredNodeIdx] = useState<number | null>(null)

  // Compute live analysis whenever customText or selectedModel changes
  const analysis: Result | null = useMemo(() => {
    return analyzeText(customText, selectedModel, 'auto')
  }, [customText, selectedModel])

  // Preset switch handler
  const handleSelectPreset = (preset: Preset) => {
    setSelectedPresetId(preset.id)
    setCustomText(preset.text)
    setSelectedNodeIdx(0)
  }

  // Pre-calculate circular node positions for the SVG sentence graph
  const graphCoords = useMemo(() => {
    if (!analysis) return []
    const count = analysis.sentences.length
    const cx = 200
    const cy = 150
    const rx = 140
    const ry = 100
    return analysis.sentences.map((_, i) => {
      const angle = (i / count) * Math.PI * 2 - Math.PI / 2
      return {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      }
    })
  }, [analysis])

  const activeSentence = analysis && selectedNodeIdx !== null && analysis.sentences[selectedNodeIdx]
    ? {
        text: analysis.sentences[selectedNodeIdx],
        index: selectedNodeIdx + 1,
        length: analysis.lens[selectedNodeIdx] || 0,
      }
    : null

  return (
    <Section
      id="how-it-works"
      badge="Interactive Walkthrough (Demo)"
      title="See How MVGR-AI Operates in Practice"
      text="Follow this 4-step illustration to see how raw text is decomposed into structural and lexical signals. For trained MVGR-AI model predictions, use the API-backed Workstation."
      note="Client-side heuristic illustration only (not the trained MVGR-AI deterministic + GNN fusion model)."
      actionButton={
        <div className="flex items-center gap-2">
          <a
            href="#/dashboard"
            className="inline-flex items-center gap-2 rounded-full bg-deep px-5 py-2.5 text-xs sm:text-sm font-semibold text-white shadow-md shadow-violet/20 hover:bg-violet transition-all"
          >
            <span>Open in Full Workstation</span>
            <ExternalLink size={14} />
          </a>
        </div>
      }
    >
      {/* 4-Step Interactive Progress Stepper */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:gap-3">
        {STEPS.map((s) => {
          const isCurrent = activeStep === s.step
          const isDone = activeStep > s.step
          return (
            <button
              key={s.step}
              onClick={() => setActiveStep(s.step)}
              className={`group flex flex-col text-left rounded-2xl p-3.5 sm:p-4 border transition-all ${
                isCurrent
                  ? 'border-violet bg-white shadow-md shadow-violet/10 ring-2 ring-violet/20 dark:border-violet-500 dark:bg-[#181330] dark:shadow-[0_8px_24px_rgba(124,58,237,0.2)]'
                  : isDone
                  ? 'border-purple-200 bg-white/70 hover:bg-white dark:border-purple-900/50 dark:bg-[#151028]/70 dark:hover:bg-[#1A1434]'
                  : 'border-white/80 bg-white/40 hover:bg-white/60 dark:border-purple-900/30 dark:bg-[#151028]/40 dark:hover:bg-[#181330]'
              }`}
            >
              <div className="flex items-center justify-between">
                <span
                  className={`grid h-7 w-7 place-items-center rounded-xl text-xs font-bold font-mono transition-colors ${
                    isCurrent
                      ? 'bg-violet text-white'
                      : isDone
                      ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300'
                      : 'bg-lilac/70 text-slate-700 dark:bg-purple-900/50 dark:text-purple-300'
                  }`}
                >
                  {isDone ? '✓' : s.step}
                </span>
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 group-hover:text-deep transition-colors dark:text-purple-300/60 dark:group-hover:text-purple-200">
                  {s.badge}
                </span>
              </div>
              <h4 className="mt-2 text-sm sm:text-base font-bold text-ink leading-tight dark:text-purple-50">
                {s.title}
              </h4>
              <p className="mt-1 line-clamp-1 text-xs text-slate-500 dark:text-purple-300/60">
                {s.subtitle}
              </p>
            </button>
          )
        })}
      </div>

      {/* Preset Selector Bar */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/90 bg-white/80 p-3 sm:p-4 shadow-sm backdrop-blur-md dark:border-purple-800/40 dark:bg-[#16112C]/80">
        <div className="flex items-center gap-2">
          <Sparkles size={18} className="text-violet" />
          <span className="text-sm font-bold text-slate-700 dark:text-purple-200">Quick Benchmark Presets:</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {PRESETS.map((p) => {
            const Icon = p.icon
            const isSelected = selectedPresetId === p.id
            return (
              <button
                key={p.id}
                onClick={() => handleSelectPreset(p)}
                className={`flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs sm:text-sm font-semibold border transition-all ${
                  isSelected
                    ? 'border-violet bg-lilac/60 text-deep shadow-sm dark:border-violet-500 dark:bg-purple-900/60 dark:text-purple-100'
                    : 'border-slate-200 bg-white text-slate-600 hover:border-purple-300 hover:text-ink dark:border-purple-900/50 dark:bg-[#1E173A] dark:text-purple-200/80 dark:hover:border-purple-700'
                }`}
              >
                <Icon size={15} />
                <span>{p.label}</span>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold border ${p.badgeColor}`}>
                  {p.category}
                </span>
              </button>
            )
          })}
        </div>
      </div>

      {/* Main Interactive Work Area */}
      <div className="mt-5 grid gap-5 lg:grid-cols-[1.2fr_0.8fr]">
        {/* Left Column: Interactive Screen for Current Step */}
        <Panel className="flex flex-col justify-between">
          <div>
            {/* Step Header */}
            <div className="flex items-center justify-between border-b border-lilac/40 pb-3 dark:border-purple-900/40">
              <div>
                <span className="text-xs font-bold uppercase tracking-wider text-violet dark:text-purple-300">
                  {STEPS[activeStep - 1].badge}
                </span>
                <h3 className="text-xl font-extrabold text-ink dark:text-purple-50">
                  {STEPS[activeStep - 1].title}
                </h3>
              </div>
              <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-600 dark:bg-purple-950/60 dark:text-purple-300">
                Step {activeStep} of 4
              </span>
            </div>

            {/* Dynamic Step View Content */}
            <div className="mt-4">
              {/* Step 1: Input & Configuration */}
              {activeStep === 1 && (
                <div className="space-y-4">
                  <div className="flex items-center justify-between text-xs text-slate-500 dark:text-purple-300/70">
                    <label htmlFor="demo-text-input" className="font-semibold text-slate-700 dark:text-purple-200">
                      Editable Document Paragraph:
                    </label>
                    <span className="font-mono">
                      {(customText.trim().match(/\S+/g) || []).length} words · {customText.length} chars
                    </span>
                  </div>

                  <textarea
                    id="demo-text-input"
                    value={customText}
                    onChange={(e) => {
                      setCustomText(e.target.value)
                      setSelectedPresetId('custom')
                    }}
                    rows={6}
                    placeholder="Type or paste at least 2 sentences to see the real-time graph generate..."
                    className="w-full resize-none rounded-xl border border-lilac/80 bg-white/90 p-3.5 text-sm sm:text-base leading-relaxed text-slate-800 outline-none transition focus:border-violet focus:ring-2 focus:ring-violet/20 dark:border-purple-800/60 dark:bg-[#1A1434] dark:text-purple-50"
                  />

                  {/* Preset Context Callout */}
                  {selectedPresetId !== 'custom' && (
                    <div className="rounded-xl border border-purple-100 bg-purple-50/50 p-3 text-xs text-slate-600 flex items-start gap-2.5 dark:border-purple-800/40 dark:bg-purple-950/30 dark:text-purple-300/80">
                      <Info size={16} className="text-violet shrink-0 mt-0.5" />
                      <div>
                        <span className="font-bold text-slate-800 dark:text-purple-200">
                          Why this sample matters:
                        </span>{' '}
                        {PRESETS.find((p) => p.id === selectedPresetId)?.description}
                      </div>
                    </div>
                  )}

                  {/* Model Mode Selector */}
                  <div className="pt-2">
                    <span className="block text-xs font-bold text-slate-700 mb-2 dark:text-purple-200">
                      Select Heuristic Preview Mode:
                    </span>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {[
                        ['multi', 'Combined Heuristic', 'Lexical + Struct + Overlap'],
                        ['lex', 'Lexical Cues', 'Phrases & Style'],
                        ['str', 'Cadence Cues', 'Length & Burstiness'],
                        ['sem', 'Token Overlap', 'Sentence Co-occurrence'],
                      ].map(([id, title, sub]) => (
                        <button
                          key={id}
                          onClick={() => setSelectedModel(id)}
                          className={`rounded-xl p-2.5 text-left border text-xs transition ${
                            selectedModel === id
                              ? 'border-violet bg-lilac/60 text-deep font-bold dark:border-violet-500 dark:bg-purple-900/60 dark:text-purple-100'
                              : 'border-slate-200 bg-white/70 text-slate-600 hover:border-purple-200 dark:border-purple-900/50 dark:bg-[#1C1636] dark:text-purple-300/80'
                          }`}
                        >
                          <div className="font-semibold text-ink leading-tight dark:text-purple-100">{title}</div>
                          <div className="text-[10px] text-slate-500 mt-0.5 dark:text-purple-400/60">{sub}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* Step 2: Multi-View Feature Extraction */}
              {activeStep === 2 && (
                <div className="space-y-4">
                  <p className="text-sm text-slate-600 leading-relaxed dark:text-purple-200/80">
                    This browser illustration computes three lightweight demo cues (whereas the backend MVGR-AI model uses Deterministic features + Lexical &amp; Syntactic graphs):
                  </p>

                  <div className="grid gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-lilac/60 bg-white/80 p-3.5 dark:border-purple-800/40 dark:bg-[#1C1636]">
                      <div className="flex items-center gap-2 text-violet dark:text-purple-300">
                        <FileText size={18} />
                        <h5 className="font-bold text-sm text-ink dark:text-purple-50">1. Lexical Cues (Demo)</h5>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500 dark:text-purple-300/60">
                        Tracks formal connective phrases &amp; repetition.
                      </p>
                      <div className="mt-3 flex items-baseline justify-between border-t border-lilac/30 pt-2 dark:border-purple-900/40">
                        <span className="text-xs text-slate-500 dark:text-purple-400">Stock Triggers:</span>
                        <span className="font-mono text-base font-extrabold text-deep dark:text-purple-200">
                          {analysis?.hits || 0} hits
                        </span>
                      </div>
                    </div>

                    <div className="rounded-xl border border-lilac/60 bg-white/80 p-3.5 dark:border-purple-800/40 dark:bg-[#1C1636]">
                      <div className="flex items-center gap-2 text-violet dark:text-purple-300">
                        <Layers size={18} />
                        <h5 className="font-bold text-sm text-ink dark:text-purple-50">2. Cadence Cues (Demo)</h5>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500 dark:text-purple-300/60">
                        Evaluates sentence length burstiness (σ/μ).
                      </p>
                      <div className="mt-3 flex items-baseline justify-between border-t border-lilac/30 pt-2 dark:border-purple-900/40">
                        <span className="text-xs text-slate-500 dark:text-purple-400">Burst Variance:</span>
                        <span className="font-mono text-base font-extrabold text-deep dark:text-purple-200">
                          {analysis ? analysis.burst.toFixed(2) : '0.00'}
                        </span>
                      </div>
                    </div>

                    <div className="rounded-xl border border-lilac/60 bg-white/80 p-3.5 dark:border-purple-800/40 dark:bg-[#1C1636]">
                      <div className="flex items-center gap-2 text-violet dark:text-purple-300">
                        <Network size={18} />
                        <h5 className="font-bold text-sm text-ink dark:text-purple-50">3. Token Overlap (Demo)</h5>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500 dark:text-purple-300/60">
                        Builds sentence-to-sentence vocabulary overlap graph.
                      </p>
                      <div className="mt-3 flex items-baseline justify-between border-t border-lilac/30 pt-2 dark:border-purple-900/40">
                        <span className="text-xs text-slate-500 dark:text-purple-400">Graph Links:</span>
                        <span className="font-mono text-base font-extrabold text-deep dark:text-purple-200">
                          {analysis?.links || 0} edges
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Feature Breakdown Table */}
                  <div className="rounded-xl border border-white/80 bg-white/70 p-4 dark:border-purple-800/40 dark:bg-[#1A1434]">
                    <h5 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2 dark:text-purple-400">
                      Extracted Sentence Breakdown
                    </h5>
                    <div className="max-h-36 overflow-y-auto divide-y divide-lilac/30 text-xs dark:divide-purple-900/40">
                      {analysis?.sentences.map((sentence, idx) => (
                        <div key={idx} className="py-1.5 flex items-start gap-2">
                          <span className="grid h-5 w-5 shrink-0 place-items-center rounded bg-lilac/70 font-mono font-bold text-deep text-[10px] dark:bg-purple-900/60 dark:text-purple-200">
                            S{idx + 1}
                          </span>
                          <span className="line-clamp-1 flex-1 text-slate-700 dark:text-purple-200">{sentence}</span>
                          <span className="font-mono text-slate-400 shrink-0 dark:text-purple-400/60">
                            {analysis.lens[idx]} words
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* Step 3: Interactive Sentence Graph Topology */}
              {activeStep === 3 && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-slate-500 dark:text-purple-300/70">
                      Click any node below to inspect that sentence's evidence:
                    </span>
                    <span className="text-xs font-semibold text-deep dark:text-purple-300">
                      {analysis?.sentences.length || 0} nodes · {analysis?.edges.length || 0} graph edges
                    </span>
                  </div>

                  {/* SVG Graph View */}
                  <div className="relative rounded-2xl border border-lilac/60 bg-gradient-to-b from-white/90 to-purple-50/40 p-2 shadow-inner dark:border-purple-800/50 dark:from-[#181232] dark:to-[#120D24]">
                    <svg viewBox="0 0 400 300" className="w-full h-56 sm:h-64 select-none">
                      {/* Connecting edges */}
                      {analysis?.edges.map((edge, i) => {
                        const source = graphCoords[edge[0]]
                        const target = graphCoords[edge[1]]
                        if (!source || !target) return null
                        const isHighlighted =
                          selectedNodeIdx === edge[0] || selectedNodeIdx === edge[1]
                        return (
                          <line
                            key={i}
                            x1={source.x}
                            y1={source.y}
                            x2={target.x}
                            y2={target.y}
                            stroke={isHighlighted ? '#7C3AED' : '#C084FC'}
                            strokeWidth={isHighlighted ? 2.5 : Math.max(1, edge[2] * 5)}
                            strokeOpacity={isHighlighted ? 0.9 : 0.4}
                          />
                        )
                      })}

                      {/* Nodes */}
                      {analysis?.sentences.map((_, i) => {
                        const coord = graphCoords[i]
                        if (!coord) return null
                        const isSelected = selectedNodeIdx === i
                        const isHovered = hoveredNodeIdx === i
                        const radius = 12 + Math.min(6, (analysis.lens[i] || 0) / 4)
                        return (
                          <g
                            key={i}
                            className="cursor-pointer transition-transform"
                            onClick={() => setSelectedNodeIdx(i)}
                            onMouseEnter={() => setHoveredNodeIdx(i)}
                            onMouseLeave={() => setHoveredNodeIdx(null)}
                          >
                            {isSelected && (
                              <circle
                                cx={coord.x}
                                cy={coord.y}
                                r={radius + 6}
                                fill="none"
                                stroke="#7C3AED"
                                strokeWidth="2"
                                strokeDasharray="3 3"
                                className="animate-spin"
                                style={{ transformOrigin: `${coord.x}px ${coord.y}px`, animationDuration: '6s' }}
                              />
                            )}
                            <circle
                              cx={coord.x}
                              cy={coord.y}
                              r={radius}
                              fill={isSelected ? '#7C3AED' : isHovered ? '#9333EA' : '#A855F7'}
                              stroke="#FFFFFF"
                              strokeWidth="2.5"
                              className="shadow-md"
                            />
                            <text
                              x={coord.x}
                              y={coord.y + 4}
                              textAnchor="middle"
                              fontSize="11"
                              fill="#FFFFFF"
                              fontWeight="700"
                              fontFamily="monospace"
                            >
                              S{i + 1}
                            </text>
                          </g>
                        )
                      })}
                    </svg>

                    {/* Selected Node Details Box */}
                    {activeSentence && (
                      <div className="mt-2 rounded-xl border border-purple-200 bg-white/95 p-3 text-xs shadow-sm dark:border-purple-800/60 dark:bg-[#1C1636]">
                        <div className="flex items-center justify-between border-b border-lilac/30 pb-1.5 font-bold text-ink dark:border-purple-900/40 dark:text-purple-100">
                          <span className="flex items-center gap-1.5 text-deep dark:text-purple-300">
                            <span className="h-2 w-2 rounded-full bg-violet" />
                            Inspecting Node S{activeSentence.index} ({activeSentence.length} words)
                          </span>
                          <span className="text-[11px] font-normal text-slate-500 dark:text-purple-400/60">
                            Click other nodes to switch
                          </span>
                        </div>
                        <p className="mt-1.5 text-slate-700 italic dark:text-purple-200">
                          "{activeSentence.text}"
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Step 4: Explainable Decision & Verification */}
              {activeStep === 4 && (
                <div className="space-y-4">
                  {analysis ? (
                    <div className="rounded-2xl border border-white/90 bg-white/90 p-4 shadow-sm dark:border-purple-800/50 dark:bg-[#1A1434]">
                      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-lilac/40 pb-3 dark:border-purple-900/40">
                        <div>
                          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider dark:text-purple-400">
                            Heuristic Preview (Demo Only)
                          </span>
                          <h4 className="text-2xl font-black text-ink flex items-center gap-2 dark:text-purple-50">
                            {analysis.label}
                            <span
                              className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                                analysis.label === 'AI-generated'
                                  ? 'bg-rose-100 text-rose-700 dark:bg-rose-950/70 dark:text-rose-300'
                                  : analysis.label === 'Human-written'
                                  ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300'
                                  : 'bg-purple-100 text-purple-700 dark:bg-purple-950/70 dark:text-purple-300'
                              }`}
                            >
                              {analysis.score}% Heuristic Index
                            </span>
                          </h4>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-xs text-slate-500 dark:text-purple-400">Model Confidence:</span>
                          <span className="font-mono text-sm font-bold text-slate-600 dark:text-purple-300">
                            Not connected (demo)
                          </span>
                        </div>
                      </div>

                      {/* 3-View Score Bars */}
                      <div className="mt-4 space-y-3">
                        {analysis.views.map(([viewTitle, score]) => (
                          <div key={viewTitle}>
                            <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-purple-200">
                              <span>{viewTitle}</span>
                              <span className="font-mono font-bold text-deep dark:text-purple-300">{score}%</span>
                            </div>
                            <div className="mt-1 h-2 overflow-hidden rounded-full bg-lilac/60 dark:bg-purple-950/80">
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${score}%` }}
                                transition={{ duration: 0.6 }}
                                className="h-full rounded-full bg-gradient-to-r from-deep via-violet to-purple"
                              />
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Evidence Checklist */}
                      <div className="mt-4 rounded-xl bg-purple-50/60 p-3 text-xs text-slate-700 space-y-1.5 border border-purple-100 dark:bg-purple-950/30 dark:border-purple-800/40 dark:text-purple-200">
                        <span className="font-bold text-ink block mb-1 dark:text-purple-100">
                          Auditable Evidence Points:
                        </span>
                        <div className="flex items-center gap-2">
                          <CheckCircle2 size={14} className="text-emerald-600 shrink-0 dark:text-emerald-400" />
                          <span>
                            {analysis.hits > 0
                              ? `Detected ${analysis.hits} characteristic transition formula${analysis.hits > 1 ? 's' : ''}`
                              : 'Low formal template density; natural colloquial syntax'}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <CheckCircle2 size={14} className="text-emerald-600 shrink-0 dark:text-emerald-400" />
                          <span>
                            {analysis.burst < 0.35
                              ? `Low sentence-length variation (${analysis.burst.toFixed(2)}) indicates synthetic regularity`
                              : `High burstiness (${analysis.burst.toFixed(2)}) reflects authentic human prose cadence`}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <CheckCircle2 size={14} className="text-emerald-600 shrink-0 dark:text-emerald-400" />
                          <span>
                            {analysis.links > 2
                              ? `Sentence co-occurrence graph has ${analysis.links} dense edges`
                              : `Sparse inter-sentence lexical repetition (${analysis.links} links)`}
                          </span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500 dark:text-purple-400">Enter text in Step 1 to generate decision.</p>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Stepper Navigation Buttons */}
          <div className="mt-6 flex items-center justify-between border-t border-lilac/40 pt-4 dark:border-purple-900/40">
            <button
              onClick={() => setActiveStep((curr) => Math.max(1, curr - 1))}
              disabled={activeStep === 1}
              className={`flex items-center gap-1.5 rounded-full px-4 py-2 text-xs sm:text-sm font-semibold transition ${
                activeStep === 1
                  ? 'opacity-40 cursor-not-allowed text-slate-400 dark:text-purple-400/40'
                  : 'text-slate-700 hover:bg-lilac/50 hover:text-ink dark:text-purple-200 dark:hover:bg-purple-900/50'
              }`}
            >
              ← Previous Step
            </button>

            <div className="flex items-center gap-2">
              {activeStep < 4 ? (
                <button
                  onClick={() => setActiveStep((curr) => Math.min(4, curr + 1))}
                  className="flex items-center gap-2 rounded-full bg-gradient-to-r from-deep to-violet px-5 py-2 text-xs sm:text-sm font-bold text-white shadow-md shadow-violet/20 hover:shadow-lg transition-all"
                >
                  <span>Next: {STEPS[activeStep].title}</span>
                  <ArrowRight size={15} />
                </button>
              ) : (
                <a
                  href="#/dashboard"
                  className="flex items-center gap-2 rounded-full bg-gradient-to-r from-emerald-600 to-teal-600 px-6 py-2 text-xs sm:text-sm font-bold text-white shadow-md shadow-emerald-600/20 hover:shadow-lg transition-all"
                >
                  <span>Open Full Dashboard</span>
                  <ArrowRight size={15} />
                </a>
              )}
            </div>
          </div>
        </Panel>

        {/* Right Column: Live Context & Feature Walkthrough Cards */}
        <div className="flex flex-col gap-4">
          {/* Key Advantage Card */}
          <Panel className="bg-gradient-to-br from-white/90 via-white/80 to-purple-50/70 dark:from-[#181330] dark:via-[#16102C] dark:to-[#120D24]">
            <div className="flex items-center gap-2.5 text-deep dark:text-purple-300">
              <Eye size={20} />
              <h4 className="font-extrabold text-base text-ink dark:text-purple-50">
                Why Graph Representations Win
              </h4>
            </div>
            <p className="mt-2 text-xs sm:text-sm text-slate-600 leading-relaxed dark:text-purple-200/80">
              Standard AI detectors only look at isolated word probabilities (perplexity). MVGR-AI builds a <b>relational graph</b> that captures how sentences build on each other, exposing unnatural cohesion or synthetic paragraph rhythms that bypass simple detectors.
            </p>
            <div className="mt-3 grid grid-cols-2 gap-2 text-xs font-semibold">
              <div className="rounded-lg bg-white/80 p-2.5 border border-purple-100 dark:border-purple-800/40 dark:bg-[#1E173A]">
                <span className="text-slate-400 block text-[10px] uppercase dark:text-purple-400/60">Traditional NLP</span>
                <span className="text-slate-700 dark:text-purple-200">Perplexity & N-grams</span>
              </div>
              <div className="rounded-lg bg-lilac/60 p-2.5 border border-purple-200 dark:border-purple-700/60 dark:bg-purple-900/50">
                <span className="text-deep block text-[10px] uppercase font-bold dark:text-purple-200">MVGR-AI Engine</span>
                <span className="text-deep font-bold dark:text-purple-100">2-View Graphs + Det. Fusion</span>
              </div>
            </div>
          </Panel>

          {/* User Guide Card: What to do in each state */}
          <Panel>
            <div className="flex items-center gap-2 text-slate-700 mb-2 dark:text-purple-200">
              <HelpCircle size={18} className="text-violet dark:text-purple-300" />
              <h4 className="font-bold text-sm text-ink dark:text-purple-50">Interactive Testing Tips</h4>
            </div>
            <ul className="space-y-2 text-xs text-slate-600 dark:text-purple-200/80">
              <li className="flex items-start gap-2">
                <span className="grid h-4 w-4 shrink-0 place-items-center rounded-full bg-lilac text-[10px] font-bold text-deep mt-0.5 dark:bg-purple-900/60 dark:text-purple-200">
                  1
                </span>
                <span>
                  Switch between <b>AI-Generated Essay</b> and <b>Human Casual Narrative</b> above to observe the immediate change in graph topology.
                </span>
              </li>
              <li className="flex items-start gap-2">
                <span className="grid h-4 w-4 shrink-0 place-items-center rounded-full bg-lilac text-[10px] font-bold text-deep mt-0.5 dark:bg-purple-900/60 dark:text-purple-200">
                  2
                </span>
                <span>
                  Go to <b>Step 3</b> and click any node to read the underlying sentence and its lexical connections.
                </span>
              </li>
              <li className="flex items-start gap-2">
                <span className="grid h-4 w-4 shrink-0 place-items-center rounded-full bg-lilac text-[10px] font-bold text-deep mt-0.5 dark:bg-purple-900/60 dark:text-purple-200">
                  3
                </span>
                <span>
                  Edit the paragraph directly in <b>Step 1</b> to test your own writing or recent LLM outputs.
                </span>
              </li>
            </ul>
          </Panel>

          {/* Quick jump to production dashboard */}
          <div className="rounded-2xl border border-dashed border-purple-300 bg-lilac/30 p-4 text-center dark:border-purple-800/60 dark:bg-purple-950/30">
            <h5 className="text-xs font-bold uppercase tracking-wider text-deep dark:text-purple-300">
              Need Multi-Document Batch Processing?
            </h5>
            <p className="mt-1 text-xs text-slate-600 dark:text-purple-300/80">
              The full workspace supports side-by-side comparative analysis, audit history, and graph exports.
            </p>
            <a
              href="#/dashboard"
              className="mt-3 inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2 text-xs font-bold text-deep shadow-sm hover:bg-purple-50 transition-colors dark:bg-purple-900/60 dark:text-purple-100 dark:hover:bg-purple-800/60"
            >
              <span>Launch Workstation</span>
              <ArrowRight size={13} />
            </a>
          </div>
        </div>
      </div>
    </Section>
  )
}
