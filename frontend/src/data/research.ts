import type { TaskName } from '../lib/api'

export interface LandingStatItem {
  id: string
  value: string
  label: string
}

export interface ResearchContribution {
  id: string
  title: string
  detail: string
}

export const TASKS: [TaskName, string][] = [
  ['task2', 'Task 2 · Human original vs AI generated (recommended)'],
  ['task1', 'Task 1 · Human vs LLM paraphrase'],
  ['task5', 'Task 5 · Human original vs deep AI paraphrase'],
  ['biscope_ai_only', 'BiScope · AI original vs AI paraphrased'],
]

export const TASK_CLASSES: Record<TaskName, string[]> = {
  task1: ['human_produced_paraphrase', 'llm_produced_paraphrase'],
  task2: ['human_original', 'ai_generated'],
  task5: ['human_original', 'deep_ai_paraphrase'],
  biscope_ai_only: ['ai_original', 'ai_paraphrased'],
}

export const LANDING_STATS: LandingStatItem[] = [
  { id: 'records', value: '10,000', label: 'Dataset Records' },
  { id: 'views', value: '2 Views', label: 'Lexical & Syntactic' },
  { id: 'val-f1', value: '0.9620', label: 'Task 1 Val Macro-F1' },
]

export const RESEARCH_OVERVIEW_COPY = {
  badge: 'Research Overview',
  title: 'Understanding Text Beyond Words.',
  summary:
    'MVGR-AI investigates whether two-view document graphs (lexical co-occurrence and syntactic dependency) and GNN v1/v2 add complementary signal beyond deterministic stylometric, Writeprints, and GLTR features under a strict connected-component validation protocol.',
  protocolSummary:
    'Built from 10,000 PADBen (7,157) and BiScope (2,843) records with group-disjoint outer train/validation splits (no independent test set). Watermark verification remains evidence-only.',
  contributions: [
    {
      id: 'dataset-sources',
      title: 'PADBen & BiScope Corpus (10,000 records)',
      detail: '2,148 human and 7,852 AI texts across four task cohorts with strict group-disjoint splits.',
    },
    {
      id: 'deterministic-branch',
      title: 'Deterministic Feature Branch',
      detail: 'Stylometry, Writeprints, and local GPT-2 GLTR features (plus evidence-only watermark checks).',
    },
    {
      id: 'graph-gnn',
      title: 'Two-View Graph & GNN v1 / v2',
      detail: 'Token-occurrence lexical co-occurrence and syntactic dependency graphs scored across two GNN families.',
    },
    {
      id: 'strict-fusion',
      title: 'OOF Fusion & Leakage Control',
      detail: 'Connected-component splitting (0 shared source/near-duplicate pairs) and OOF-selected task fusion.',
    },
  ] satisfies ResearchContribution[],
}

export const RESEARCH_LIMITATIONS: string[] = [
  'Recorded metrics are task-specific outer-validation results; no independent test set exists for the four finalized tasks.',
  'Task 5 is severely imbalanced (39 human_original vs 664 deep_ai_paraphrase in validation); macro-F1 and minority recall must be read alongside accuracy.',
  'Absence of a watermark or unavailable fingerprint index is never proof of human authorship.',
  'Fingerprint similarity indicates textual resemblance to a reference, not proof of common authorship.',
]

export const BIBTEX_REFERENCE = `@unpublished{mvgr2026multiview,
  title={When Do Graphs Help? Multi-View Graph Evidence for Paraphrased AI-Text Detection},
  author={MVGR-AI Research Team},
  year={2026},
  note={Unpublished manuscript; outer-validation study on 10,000 PADBen/BiScope records}
}`

