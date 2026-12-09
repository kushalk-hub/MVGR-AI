export interface DatasetDistributionItem {
  label: string
  count: number
  percentage: number
  color: string
}

export interface DatasetSplitRow {
  taskId: 'task1' | 'task2' | 'task5' | 'biscope_ai_only'
  taskLabel: string
  class0Label: string
  class0Count: number
  class1Label: string
  class1Count: number
  cohortTotal: number
  train: number
  validation: number
  test: number
  notes?: string
}

export interface DatasetPreviewRecord {
  index: string
  sampleId: string
  textPreview: string
  authorshipLabel: 'Human' | 'AI'
  textType: 'original' | 'paraphrased' | 'deep_paraphrased' | 'unknown'
  sourceDataset: 'PADBen' | 'BiScope'
  sourceTask: string
}

export interface DatasetMetadata {
  fileName: string
  sha256Short: string
  totalRecords: number
  validRecords: number
  duplicateTexts: number
  authorshipCounts: {
    human: number
    ai: number
    imbalanceRatio: number
  }
  sourceCounts: {
    padben: number
    biscope: number
  }
  textTypeCounts: {
    label: string
    key: string
    count: number
    percentage: number
    humanCount: number
    aiCount: number
  }[]
  domainCounts: {
    label: string
    count: number
    percentage: number
  }[]
  splitProtocol: string
  hasIndependentTestSet: boolean
  taskSplits: DatasetSplitRow[]
  previewRecords: DatasetPreviewRecord[]
  nonExclusivityNote: string
}

export const DATASET_METADATA: DatasetMetadata = {
  fileName: '10000.csv',
  sha256Short: '736a7ea9...57ad9',
  totalRecords: 10000,
  validRecords: 10000,
  duplicateTexts: 0,
  authorshipCounts: {
    human: 2148,
    ai: 7852,
    imbalanceRatio: 3.66,
  },
  sourceCounts: {
    padben: 7157,
    biscope: 2843,
  },
  textTypeCounts: [
    {
      label: 'Original',
      key: 'original',
      count: 1694,
      percentage: 16.9,
      humanCount: 446,
      aiCount: 1248,
    },
    {
      label: 'Paraphrased',
      key: 'paraphrased',
      count: 3333,
      percentage: 33.3,
      humanCount: 986,
      aiCount: 2347,
    },
    {
      label: 'Deep Paraphrased',
      key: 'deep_paraphrased',
      count: 3333,
      percentage: 33.3,
      humanCount: 0,
      aiCount: 3333,
    },
    {
      label: 'Unmarked (Task 2)',
      key: 'unknown',
      count: 1640,
      percentage: 16.4,
      humanCount: 716,
      aiCount: 924,
    },
  ],
  domainCounts: [
    { label: 'PADBen (Unlabelled Domain)', count: 7157, percentage: 71.6 },
    { label: 'BiScope · Yelp', count: 1260, percentage: 12.6 },
    { label: 'BiScope · Essay', count: 669, percentage: 6.7 },
    { label: 'BiScope · Creative', count: 619, percentage: 6.2 },
    { label: 'BiScope · Arxiv & Code', count: 295, percentage: 3.0 },
  ],
  splitProtocol:
    'Strict connected-component group-disjoint outer train/validation splits (9,750 task cohort rows + 250 BiScope human controls excluded from AI-only training). No independent test set exists in the finalized four-task splits.',
  hasIndependentTestSet: false,
  taskSplits: [
    {
      taskId: 'task1',
      taskLabel: 'Task 1 (Human vs LLM Paraphrase)',
      class0Label: 'human_produced_paraphrase',
      class0Count: 986,
      class1Label: 'llm_produced_paraphrase',
      class1Count: 1002,
      cohortTotal: 1988,
      train: 1593,
      validation: 395,
      test: 0,
    },
    {
      taskId: 'task2',
      taskLabel: 'Task 2 (Human Original vs AI)',
      class0Label: 'human_original',
      class0Count: 716,
      class1Label: 'ai_generated',
      class1Count: 924,
      cohortTotal: 1640,
      train: 1312,
      validation: 328,
      test: 0,
    },
    {
      taskId: 'task5',
      taskLabel: 'Task 5 (Human vs Deep AI Paraphrase)',
      class0Label: 'human_original',
      class0Count: 196,
      class1Label: 'deep_ai_paraphrase',
      class1Count: 3333,
      cohortTotal: 3529,
      train: 2826,
      validation: 703,
      test: 0,
      notes: 'Severely imbalanced (196 Class-0 vs 3,333 Class-1; 39 Class-0 validation rows).',
    },
    {
      taskId: 'biscope_ai_only',
      taskLabel: 'BiScope (AI Original vs AI Paraphrased)',
      class0Label: 'ai_original',
      class0Count: 1248,
      class1Label: 'ai_paraphrased',
      class1Count: 1345,
      cohortTotal: 2593,
      train: 2075,
      validation: 518,
      test: 0,
      notes: '250 BiScope human rows are excluded from AI-only training and reported separately.',
    },
  ],
  previewRecords: [
    {
      index: '1',
      sampleId: 'PADBen_sentence-pair-task5_train_10044_1',
      textPreview: 'The Federal Open Market Committee meeting gets under way on Tuesday with a monetary policy…',
      authorshipLabel: 'Human',
      textType: 'original',
      sourceDataset: 'PADBen',
      sourceTask: 'sentence-pair-task5',
    },
    {
      index: '2',
      sampleId: 'PADBen_exhaustive-task1_train_1003_0',
      textPreview: 'Ayeza Khan ( born Aiza Khan on 15 January ,1991 ) , also known as Kinza Khan , is a…',
      authorshipLabel: 'Human',
      textType: 'paraphrased',
      sourceDataset: 'PADBen',
      sourceTask: 'exhaustive-task1',
    },
    {
      index: '3',
      sampleId: 'PADBen_exhaustive-task5_train_10041_0',
      textPreview: "Mark McInnes, the company's new chief executive and a former David Jones official, is to…",
      authorshipLabel: 'AI',
      textType: 'deep_paraphrased',
      sourceDataset: 'PADBen',
      sourceTask: 'exhaustive-task5',
    },
    {
      index: '4',
      sampleId: 'BiScope_train_10021_0',
      textPreview: 'In a world where everyone is born with a bracelet that glows brighter the closer they get…',
      authorshipLabel: 'AI',
      textType: 'original',
      sourceDataset: 'BiScope',
      sourceTask: 'BiScope',
    },
    {
      index: '5',
      sampleId: 'BiScope_train_11759_0',
      textPreview: 'As I lay on the chilly, sterile operating table, my heart raced with a blend of fear and…',
      authorshipLabel: 'AI',
      textType: 'paraphrased',
      sourceDataset: 'BiScope',
      sourceTask: 'BiScope',
    },
  ],
  nonExclusivityNote:
    'Original (1,694) and paraphrased (3,333) text_type counts span both Human (label=0) and AI (label=1) records and are not mutually exclusive with authorship labels; 3,333 rows are deep_paraphrased (AI) and 1,640 Task 2 rows have unmarked text_type.',
}

export function getAuthorshipDistribution(): DatasetDistributionItem[] {
  const { human, ai } = DATASET_METADATA.authorshipCounts
  const total = DATASET_METADATA.totalRecords
  return [
    {
      label: 'AI-authored (label=1)',
      count: ai,
      percentage: Number(((ai / total) * 100).toFixed(1)),
      color: '#7C3AED',
    },
    {
      label: 'Human-authored (label=0)',
      count: human,
      percentage: Number(((human / total) * 100).toFixed(1)),
      color: '#C084FC',
    },
  ]
}

export function getSourceDistribution(): DatasetDistributionItem[] {
  const { padben, biscope } = DATASET_METADATA.sourceCounts
  const total = DATASET_METADATA.totalRecords
  return [
    {
      label: 'PADBen',
      count: padben,
      percentage: Number(((padben / total) * 100).toFixed(1)),
      color: '#7C3AED',
    },
    {
      label: 'BiScope',
      count: biscope,
      percentage: Number(((biscope / total) * 100).toFixed(1)),
      color: '#C084FC',
    },
  ]
}

