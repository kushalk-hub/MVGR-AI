export interface GraphViewSpec {
  id: 'lexical' | 'syntactic'
  title: string
  subtitle: string
  nodeDefinition: string
  edgeDefinition: string
  corpusNodes: number
  corpusEdges: number
  corpusSamples: number
}

export interface DeterministicFamilySpec {
  id: 'stylometry' | 'writeprints' | 'gltr' | 'watermark'
  name: string
  candidateFeatures: number
  role: string
  summary: string
}

export interface GnnV2ConfigSpec {
  architecture: string
  pooling: string
  hiddenSize: number
  layers: number
  dropout: number
  residual: boolean
  layerNorm: boolean
  embeddingSource: string
  embeddingDim: number
  numericNodeFeatures: string[]
  views: string[]
}

export const GRAPH_VIEWS: GraphViewSpec[] = [
  {
    id: 'lexical',
    title: 'Lexical Co-occurrence',
    subtitle: 'Undirected token window (5)',
    nodeDefinition: 'Distinct normalized tokens per document (first occurrence position, stopword flag).',
    edgeDefinition: 'Undirected sentence-local co-occurrence edges within a 5-token window.',
    corpusNodes: 534654,
    corpusEdges: 3170595,
    corpusSamples: 10000,
  },
  {
    id: 'syntactic',
    title: 'Syntactic Dependency',
    subtitle: 'Directed head → child edges',
    nodeDefinition: 'Non-punctuation token occurrences with POS tag, sentence index, and position.',
    edgeDefinition: 'Directed dependency arcs from syntactic head to child (spaCy en_core_web_sm).',
    corpusNodes: 919678,
    corpusEdges: 869568,
    corpusSamples: 10000,
  },
]

export const DETERMINISTIC_FAMILIES: DeterministicFamilySpec[] = [
  {
    id: 'stylometry',
    name: 'Stylometry',
    candidateFeatures: 140,
    role: 'Model input',
    summary: 'Vocabulary richness, sentence length, punctuation, POS, syntactic, and readability metrics.',
  },
  {
    id: 'writeprints',
    name: 'Writeprints',
    candidateFeatures: 301,
    role: 'Model input',
    summary: 'Train-only bounded sparse character, word, and POS n-grams plus function-word frequencies.',
  },
  {
    id: 'gltr',
    name: 'GLTR',
    candidateFeatures: 19,
    role: 'Model input',
    summary: 'Local GPT-2 next-token probability, rank, entropy, and perplexity statistics.',
  },
  {
    id: 'watermark',
    name: 'Watermark',
    candidateFeatures: 8,
    role: 'Evidence only (0 model inputs)',
    summary: 'Protocol-scoped green-list statistics; never used as a classification feature.',
  },
]

export const GNN_V2_CONFIG: GnnV2ConfigSpec = {
  architecture: 'GCN + attention pooling',
  pooling: 'attn',
  hiddenSize: 32,
  layers: 2,
  dropout: 0.2,
  residual: true,
  layerNorm: true,
  embeddingSource: 'Frozen BERT-Tiny WordPiece mean embeddings',
  embeddingDim: 128,
  numericNodeFeatures: [
    'is_stopword',
    'is_punctuation',
    'position_norm',
    'degree_norm',
    'edge_weight_mean',
    'edge_distance_mean',
  ],
  views: ['lexical', 'syntactic'],
}

export const HERO_VIEW_BADGES = [
  {
    id: 'lexical',
    title: 'Lexical View',
    subtitle: 'Co-occurrence edges',
  },
  {
    id: 'syntactic',
    title: 'Syntactic View',
    subtitle: 'Dependency edges',
  },
  {
    id: 'deterministic',
    title: 'Deterministic Branch',
    subtitle: 'Stylometry · Writeprints · GLTR',
  },
] as const

export const ARCHITECTURE_WORKFLOW_STEPS: [string, string][] = [
  [
    'Deterministic Feature Branch',
    'Stylometry (140) → Writeprints (301) → GLTR (19) → Watermark (evidence-only) → train-only XGBoost score.',
  ],
  [
    'Tokenization & Graph Construction',
    'Build two complementary views per text: undirected Lexical co-occurrence and directed Syntactic dependency graphs.',
  ],
  [
    'Node & Edge Graph Features',
    'Encode token-occurrence nodes with 6 numeric attributes and frozen 128d BERT-Tiny embeddings.',
  ],
  [
    'GNN v1 & GNN v2 Learning',
    'GNN v1 (GCN/GraphSAGE/GAT, mean pool) and GNN v2 (2-layer GCN + attention pooling, h=32, dropout=0.2, residual + LayerNorm).',
  ],
  [
    'Task-Specific Fusion Model',
    'Combine deterministic + GNN probabilities via OOF-selected weighted averaging (Tasks 1, 2, BiScope) or logistic stacking (Task 5).',
  ],
  [
    'Honest Evidence Report',
    'Output task-scoped class probabilities, graph views, and explicit limitations without fabricating missing evidence.',
  ],
]

export const SCHEMA_PREVIEW_EXAMPLE = {
  sampleText:
    'The Federal Open Market Committee meeting gets under way on Tuesday with a monetary policy review.',
  cards: [
    {
      title: 'Classification',
      detail: 'Task-scoped via /api/predict (live backend required)',
    },
    {
      title: 'Graph Corpus Scale',
      detail: 'Lexical 53.5 / Syntactic 92.0 avg nodes per doc',
    },
    {
      title: 'Fingerprint',
      detail: 'Not evaluated in online fusion inference',
    },
    {
      title: 'Watermark',
      detail: 'Unsupported without provider protocol/key',
    },
  ],
  evidencePoints: [
    'Deterministic branch: Stylometry, Writeprints, and local GPT-2 GLTR features',
    'Graph branch: Lexical co-occurrence + directed Syntactic dependency views',
    'Task-specific OOF fusion: Weighted averaging or logistic stacking',
    'No watermark or fingerprint match is fabricated when unconfigured',
  ],
}

