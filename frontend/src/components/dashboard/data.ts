import type { Row } from './heuristics'

export const fmtShort = (ts: number) => new Date(ts).toLocaleString('en', { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false })
export const fmtLong = (ts: number) => new Date(ts).toLocaleString('en', { month: 'short', day: 'numeric', year: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })

const HEAD: [string, string, boolean, boolean, [number, number, number, number]][] = [
  ['The rapid advancement of AI models…', 'The rapid advancement of artificial intelligence has transformed various industries, enabling automation, improved decision-making, and new forms of human-computer interaction. Moreover, these transformative technologies play a pivotal role in enhancing efficiency.', true, true, [18, 14, 33, 0]],
  ['This study discusses a multi-view…', 'This study discusses a multi-view approach to representing text as graphs. Each view captures a different kind of relationship between words and sentences.', false, true, [18, 9, 18, 1]],
  ['Machine learning has significantly…', 'Machine learning has significantly improved how computers process language. Models now learn patterns from large collections of text without hand-written rules.', true, true, [17, 21, 57, 2]],
  ['In recent years, text representation…', 'In recent years, text representation has moved from simple word counts to learned embeddings. Graphs add structure that sequences alone can miss.', true, false, [16, 14, 41, 1]],
  ['AI systems require effective graph…', 'AI systems require effective graph construction to capture meaning. Poorly built graphs can hide important relations between sentences.', false, true, [16, 11, 30, 2]],
]
const POOL = [
  'Graph methods connect sentences that share vocabulary. This makes repeated themes easy to see.',
  'We walked to the market early and bought far too many peaches. They were gone by the weekend!',
  'Paraphrased passages keep the meaning of the source while changing its wording. Detecting them needs more than exact matching.',
  'The committee reviewed the proposal twice before approving the budget. Several members asked for clearer timelines.',
  'Language models can produce fluent paragraphs on almost any topic. Their style is often more uniform than human writing.',
  "I can't believe how fast the semester went. We barely had time to breathe between exams.",
  'Structural features describe how a document is organised, from sentence length to paragraph flow.',
  'Evidence-based analysis shows which parts of a text support a conclusion and which do not.',
]
const LABELS = ['AI-generated', 'Human-written', 'Paraphrased']

// Demo records only (not real analyses or persisted user history). 125 rows => 25 pages of 5, all within 30 days of the newest record.
export function buildDemoRows(): Row[] {
  const rows: Row[] = HEAD.map(([preview, text, available, graph, d], i) => ({ id: `DEMO-2026-${String(i + 1).padStart(3, '0')}`, preview, text, label: i === 0 ? 'AI-generated' : LABELS[i % 3], available, graph, isDemo: true, ts: new Date(2026, 10, d[0], d[1], d[2]).getTime() }))
  let ts = rows[4].ts
  for (let i = 5; i < 125; i++) {
    ts -= (4 * 60 + (i % 4) * 17 + 20) * 60000
    const text = POOL[i % POOL.length]
    rows.push({ id: `DEMO-2026-${String(i + 1).padStart(3, '0')}`, preview: text.slice(0, 36).trimEnd() + '…', text, label: LABELS[i % 3], available: (i * 7 + 3) % 5 !== 0, graph: (i * 3 + 1) % 6 !== 0, isDemo: true, ts })
  }
  return rows
}
