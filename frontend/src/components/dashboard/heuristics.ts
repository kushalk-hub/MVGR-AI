// Demo-only heuristics ported from the dashboard prototype. NOT the trained MVGR-AI model.
import type { AnalysisDetail, PredictResponse } from '../../lib/api'

export interface ModelEvidence {
  task: string
  status: 'ok' | 'unavailable' | 'error' | 'insufficient_evidence'
  label: string | null
  probabilities: Record<string, number> | null
  positiveClass: string
  threshold: number | null
  reason: string
  missing: string[]
  timingMs: number | null
  candidate: string | null
  probability?: number | null
  familyProbabilities?: Record<string, number> | null
  architecture?: string | null
  classes: string[]
  graphs: import('../../lib/api').GraphView[] | null
  graphReason: string | null
  evidence: import('../../lib/api').EvidenceSummary | null
  evidenceReason: string | null
  wordCount: number | null
  minimumSupportedWords: number | null
}
export interface Row { id: string; preview: string; text: string; label: string; available: boolean; graph: boolean; ts: number; isDemo?: boolean; res?: Result }
export interface Result { label: string; score: number; views: [string, number][]; hits: number; burst: number; hum: number; links: number; sentences: string[]; lens: number[]; edges: [number, number, number][]; model?: ModelEvidence }

/** Build the dashboard result model from the exact backend prediction payload. */
export function toResult(out: PredictResponse): Result {
  const probabilities = out.probabilities ?? {}
  const positive = probabilities[out.positive_class]
  return {
    label: out.label ?? (out.status === 'insufficient_evidence' ? 'Insufficient Evidence' : out.status === 'ok' ? 'Unknown' : 'Model unavailable'),
    score: positive == null ? 0 : Math.round(positive * 100),
    views: Object.entries(probabilities).map(([name, value]) => [name.replace(/_/g, ' '), Math.round(value * 100)] as [string, number]),
    hits: 0, burst: 0, hum: 0, links: 0, sentences: [], lens: [], edges: [],
    model: {
      task: out.task,
      status: out.status,
      label: out.label,
      probabilities: out.probabilities,
      positiveClass: out.positive_class,
      threshold: out.fusion?.threshold ?? null,
      reason: out.reason,
      missing: out.missing_artifacts,
      timingMs: out.timing_ms,
      candidate: out.fusion?.candidate ?? null,
      probability: out.probability ?? null,
      familyProbabilities: out.family_probabilities ?? null,
      architecture: out.architecture ?? out.fusion?.candidate ?? null,
      classes: out.classes,
      graphs: out.graphs,
      graphReason: out.graph_reason,
      evidence: out.evidence,
      evidenceReason: out.evidence_reason,
      wordCount: out.word_count,
      minimumSupportedWords: out.minimum_supported_words,
    },
  }
}

/** Convert a persisted backend analysis into the dashboard row shape. */
export function rowFromAnalysis(detail: AnalysisDetail): Row {
  const res = toResult(detail.prediction)
  const parsed = Date.parse(detail.created_at)
  return {
    id: detail.id,
    preview: detail.preview,
    text: detail.text,
    label: res.label,
    available: detail.prediction.status === 'ok',
    graph: detail.graphs.length > 0,
    isDemo: false,
    res,
    ts: Number.isFinite(parsed) ? parsed : Date.now(),
  }
}


const PH = ['moreover', 'furthermore', 'in conclusion', 'transformative', 'delve', 'crucial', 'landscape', 'leverag', 'significant', 'comprehensive', 'pivotal', 'enhanc', 'it is important', 'overall', 'rapid advancement', 'plays a']
const STOP = new Set('the a an of to and in is it that for on with as are was be this by at or from has have had its not but they their which can will'.split(' '))
const clamp = (v: number, a = 3, b = 97) => Math.max(a, Math.min(b, Math.round(v)))
const words = (s: string) => (s.toLowerCase().match(/[a-z]+/g) || []).filter(w => w.length > 3 && !STOP.has(w))

export function analyzeText(raw: string, model: string, focus: string): Result | null {
  const t = raw.trim(), S = t.split(/(?<=[.!?])\s+/).filter(s => s.length > 3)
  if (S.length < 2) return null
  const low = t.toLowerCase(), nw = (low.match(/[a-z']+/g) || []).length || 1
  const hits = PH.reduce((a, p) => a + (low.split(p).length - 1), 0), h100 = hits / nw * 100
  const L = S.map(s => s.split(/\s+/).length), m = L.reduce((a, b) => a + b) / L.length
  const burst = Math.sqrt(L.reduce((a, b) => a + (b - m) ** 2, 0) / L.length) / m
  const hum = (t.match(/\b(i|my|me|we)\b|n't|!|\b\w+'(ll|re|ve|d|m)\b/gi) || []).length
  const G = S.slice(0, 12), cw = G.map(s => new Set(words(s))), edges: [number, number, number][] = []
  let ov = 0
  for (let i = 0; i < G.length; i++) for (let j = i + 1; j < G.length; j++) {
    const a = [...cw[i]].filter(x => cw[j].has(x)).length, u = new Set([...cw[i], ...cw[j]]).size, jc = u ? a / u : 0
    ov += jc; if (jc > .08) edges.push([i, j, jc])
  }
  const avg = ov / (G.length * (G.length - 1) / 2)
  const lex = clamp(30 + h100 * 10 - hum * 4), str = clamp(75 - burst * 110 - hum * 3), sem = clamp(30 + avg * 220 + h100 * 4 - hum * 2)
  const score = model === 'lex' ? lex : model === 'str' ? str : model === 'sem' ? sem : clamp(lex * .45 + str * .3 + sem * .25)
  let label = score >= 62 ? 'AI-generated' : score <= 38 ? 'Human-written' : 'Mixed / paraphrased'
  if (focus === 'ai') label = score >= 50 ? 'AI-generated' : 'Human-written'
  if (focus === 'para') label = sem >= 50 ? 'Likely paraphrased' : 'Not paraphrased'
  return { label, score, views: [['Lexical cues (demo)', lex], ['Cadence cues (demo)', str], ['Token overlap (demo)', sem]], hits, burst, hum, links: edges.length, sentences: G, lens: L, edges }
}

export function compareTexts(a: string, b: string) {
  const A = new Set(words(a)), B = new Set(words(b)), i = [...A].filter(x => B.has(x)).length, u = new Set([...A, ...B]).size
  return u ? Math.round(i / u * 100) : 0
}
export const SAMPLES = [
  'The rapid advancement of artificial intelligence has transformed the modern landscape. Moreover, it plays a pivotal role in enhancing efficiency across comprehensive industries. Furthermore, leveraging these transformative technologies is crucial for organizations. In conclusion, the significant impact of artificial intelligence on industries will continue to grow.',
  "Honestly, I didn't expect the bus to be late again. I'd already missed my first class, so I grabbed coffee with Mia instead. We talked for ages about her dog, who ate a whole loaf of bread! Then it started pouring and we ran back to the dorm, soaked.",
  'Cities are changing because of new technology. Many local services now depend on smart tools that collect and analyse data. As a result, residents can reach public services more quickly, and planners can respond to problems sooner.',
]
export const today = () => new Date().toLocaleDateString('en', { month: 'short', day: '2-digit', year: 'numeric' })
