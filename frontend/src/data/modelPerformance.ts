import type { TaskName } from '../lib/api'

export interface ModelComparisonRow {
  method: string
  accuracy: number
  precisionClass1: number
  recallClass1: number
  macroF1: number
  balancedAccuracy: number
  rocAuc: number
  threshold: string
  isSelected?: boolean
}

export interface TaskValidationPerformance {
  task: TaskName
  taskTitle: string
  shortLabel: string
  cohortDescription: string
  nValidation: number
  class0Label: string
  class0Count: number
  class1Label: string
  class1Count: number
  selectedModel: string
  fusionRule: string
  fusionParameters: string
  decisionThreshold: number
  selectedMetrics: {
    macroF1: number
    accuracy: number
    balancedAccuracy: number
    precisionClass1: number
    recallClass1: number
    recallClass0: number
    rocAuc: number
    prAuc: number
  }
  confusionMatrix: [[number, number], [number, number]]
  rocCurve: [number, number][]
  prCurve: [number, number][]
  comparison: ModelComparisonRow[]
  caveat: string
}

export const TASK_VALIDATION_PERFORMANCE: Record<TaskName, TaskValidationPerformance> = {
  task1: {
    task: 'task1',
    taskTitle: 'Task 1 · Human vs LLM Paraphrase',
    shortLabel: 'Task 1',
    cohortDescription: 'PADBen human-produced vs LLM-produced paraphrases (n=395 outer validation)',
    nValidation: 395,
    class0Label: 'Human Para',
    class0Count: 198,
    class1Label: 'LLM Para',
    class1Count: 197,
    selectedModel: 'Deterministic + GNN v2 (weighted)',
    fusionRule: 'weighted',
    fusionParameters: '0.75 Deterministic + 0.25 GNN v2',
    decisionThreshold: 0.5,
    selectedMetrics: {
      macroF1: 0.9620,
      accuracy: 0.9620,
      balancedAccuracy: 0.9621,
      precisionClass1: 0.9417,
      recallClass1: 0.9848,
      recallClass0: 0.9394,
      rocAuc: 0.9823,
      prAuc: 0.9728,
    },
    confusionMatrix: [
      [186, 12],
      [3, 194],
    ],
    rocCurve: [
      [0.0, 0.0], [0.0, 0.0812], [0.0, 0.1624], [0.0101, 0.2284], [0.0101, 0.3096],
      [0.0152, 0.3858], [0.0152, 0.467], [0.0152, 0.5482], [0.0152, 0.6244], [0.0202, 0.7005],
      [0.0253, 0.7766], [0.0303, 0.8528], [0.0354, 0.9289], [0.0556, 0.9848], [0.1263, 0.9949],
      [0.2071, 0.9949], [0.2828, 1.0], [0.3636, 1.0], [0.4394, 1.0], [0.5202, 1.0],
      [0.601, 1.0], [0.6818, 1.0], [0.7626, 1.0], [0.8384, 1.0], [0.9192, 1.0], [1.0, 1.0],
    ],
    prCurve: [
      [0.0, 1.0], [0.0812, 1.0], [0.1624, 1.0], [0.2284, 0.9574], [0.3096, 0.9683],
      [0.3858, 0.962], [0.467, 0.9684], [0.5482, 0.973], [0.6244, 0.9762], [0.7005, 0.9718],
      [0.7766, 0.9684], [0.8528, 0.9655], [0.9289, 0.9632], [0.9848, 0.9463], [0.9949, 0.8869],
      [0.9949, 0.827], [1.0, 0.7787], [1.0, 0.7323], [1.0, 0.6937], [1.0, 0.6567],
      [1.0, 0.6234], [1.0, 0.5934], [1.0, 0.5661], [1.0, 0.5427], [1.0, 0.5198], [1.0, 0.4987],
    ],
    comparison: [
      { method: 'Majority Baseline', accuracy: 0.5013, precisionClass1: 0.0000, recallClass1: 0.0000, macroF1: 0.3339, balancedAccuracy: 0.5000, rocAuc: 0.5000, threshold: '—' },
      { method: 'Deterministic (XGBoost)', accuracy: 0.9595, precisionClass1: 0.9415, recallClass1: 0.9797, macroF1: 0.9595, balancedAccuracy: 0.9595, rocAuc: 0.9864, threshold: '0.50' },
      { method: 'GNN v1 (Lexical + Syntactic)', accuracy: 0.7570, precisionClass1: 0.7730, recallClass1: 0.7259, macroF1: 0.7567, balancedAccuracy: 0.7569, rocAuc: 0.8304, threshold: '0.50' },
      { method: 'GNN v2 (GCN + AttnPool)', accuracy: 0.7595, precisionClass1: 0.7525, recallClass1: 0.7716, macroF1: 0.7595, balancedAccuracy: 0.7595, rocAuc: 0.8374, threshold: '0.50' },
      { method: 'Selected Fusion (Det. + GNN v2)', accuracy: 0.9620, precisionClass1: 0.9417, recallClass1: 0.9848, macroF1: 0.9620, balancedAccuracy: 0.9621, rocAuc: 0.9823, threshold: '0.50', isSelected: true },
    ],
    caveat: 'Outer-validation result only (no independent test set).',
  },
  task2: {
    task: 'task2',
    taskTitle: 'Task 2 · Human Original vs AI Generated',
    shortLabel: 'Task 2',
    cohortDescription: 'PADBen registry clean human_original vs ai_generated (n=328 outer validation)',
    nValidation: 328,
    class0Label: 'Human Orig',
    class0Count: 143,
    class1Label: 'AI Gen',
    class1Count: 185,
    selectedModel: 'Deterministic + GNN v1 + GNN v2 (weighted)',
    fusionRule: 'weighted',
    fusionParameters: '0.50 Deterministic + 0.25 GNN v1 + 0.25 GNN v2',
    decisionThreshold: 0.5,
    selectedMetrics: {
      macroF1: 0.9285,
      accuracy: 0.9299,
      balancedAccuracy: 0.9275,
      precisionClass1: 0.9309,
      recallClass1: 0.9459,
      recallClass0: 0.9091,
      rocAuc: 0.9602,
      prAuc: 0.9540,
    },
    confusionMatrix: [
      [130, 13],
      [10, 175],
    ],
    rocCurve: [
      [0.0, 0.0], [0.007, 0.0649], [0.007, 0.1351], [0.007, 0.2054], [0.007, 0.2757],
      [0.007, 0.3514], [0.007, 0.4216], [0.014, 0.4865], [0.021, 0.5514], [0.021, 0.6216],
      [0.035, 0.6811], [0.035, 0.7514], [0.049, 0.8108], [0.0559, 0.8811], [0.0769, 0.9351],
      [0.1399, 0.9568], [0.2308, 0.9568], [0.2937, 0.9784], [0.3706, 0.9892], [0.4615, 0.9892],
      [0.5524, 0.9892], [0.6434, 0.9946], [0.7343, 0.9946], [0.8252, 0.9946], [0.9091, 1.0], [1.0, 1.0],
    ],
    prCurve: [
      [0.0, 1.0], [0.0649, 0.9231], [0.1351, 0.9615], [0.2054, 0.9744], [0.2757, 0.9808],
      [0.3514, 0.9848], [0.4216, 0.9873], [0.4865, 0.9783], [0.5514, 0.9714], [0.6216, 0.9746],
      [0.6811, 0.9618], [0.7514, 0.9653], [0.8108, 0.9554], [0.8811, 0.9532], [0.9351, 0.9402],
      [0.9568, 0.8985], [0.9568, 0.8429], [0.9784, 0.8117], [0.9892, 0.7754], [0.9892, 0.7349],
      [0.9892, 0.6985], [0.9946, 0.6667], [0.9946, 0.6367], [0.9946, 0.6093], [1.0, 0.5873], [1.0, 0.564],
    ],
    comparison: [
      { method: 'Majority Baseline', accuracy: 0.5640, precisionClass1: 0.5640, recallClass1: 1.0000, macroF1: 0.3606, balancedAccuracy: 0.5000, rocAuc: 0.5000, threshold: '—' },
      { method: 'Deterministic (XGBoost)', accuracy: 0.9146, precisionClass1: 0.9110, recallClass1: 0.9405, macroF1: 0.9128, balancedAccuracy: 0.9108, rocAuc: 0.9722, threshold: '0.50' },
      { method: 'GNN v1 (Lexical + Syntactic)', accuracy: 0.7713, precisionClass1: 0.7778, recallClass1: 0.8324, macroF1: 0.7647, balancedAccuracy: 0.7624, rocAuc: 0.8505, threshold: '0.50' },
      { method: 'GNN v2 (GCN + AttnPool)', accuracy: 0.7622, precisionClass1: 0.8023, recallClass1: 0.7676, macroF1: 0.7596, balancedAccuracy: 0.7614, rocAuc: 0.8335, threshold: '0.50' },
      { method: 'Selected Fusion (Det. + v1 + v2)', accuracy: 0.9299, precisionClass1: 0.9309, recallClass1: 0.9459, macroF1: 0.9285, balancedAccuracy: 0.9275, rocAuc: 0.9602, threshold: '0.50', isSelected: true },
    ],
    caveat: 'Outer-validation result only; repository audit notes Task 2 source condition requires final verification.',
  },
  task5: {
    task: 'task5',
    taskTitle: 'Task 5 · Deep AI Paraphrase',
    shortLabel: 'Task 5',
    cohortDescription: 'PADBen human_original (39) vs deep_ai_paraphrase (664) — severely imbalanced',
    nValidation: 703,
    class0Label: 'Human Orig',
    class0Count: 39,
    class1Label: 'Deep AI Para',
    class1Count: 664,
    selectedModel: 'Deterministic + GNN v1 (logistic stack)',
    fusionRule: 'stack',
    fusionParameters: 'Logistic stack (coef 7.3656 Det. + 2.6248 GNN v1, intercept -4.7578)',
    decisionThreshold: 0.85,
    selectedMetrics: {
      macroF1: 0.9122,
      accuracy: 0.9829,
      balancedAccuracy: 0.8824,
      precisionClass1: 0.9866,
      recallClass1: 0.9955,
      recallClass0: 0.7692,
      rocAuc: 0.9905,
      prAuc: 0.9994,
    },
    confusionMatrix: [
      [30, 9],
      [3, 661],
    ],
    rocCurve: [
      [0.0, 0.0], [0.0, 0.0422], [0.0, 0.0843], [0.0, 0.1265], [0.0, 0.1687],
      [0.0, 0.2123], [0.0, 0.2545], [0.0, 0.2967], [0.0, 0.3389], [0.0, 0.381],
      [0.0, 0.4232], [0.0, 0.4654], [0.0, 0.5075], [0.0, 0.5512], [0.0, 0.5934],
      [0.0, 0.6355], [0.0, 0.6777], [0.0, 0.7199], [0.0, 0.762], [0.0, 0.8042],
      [0.0, 0.8464], [0.0256, 0.8886], [0.0769, 0.9277], [0.0769, 0.9699], [0.359, 0.9955], [1.0, 1.0],
    ],
    prCurve: [
      [0.0, 1.0], [0.0422, 1.0], [0.0843, 1.0], [0.1265, 1.0], [0.1687, 1.0],
      [0.2123, 1.0], [0.2545, 1.0], [0.2967, 1.0], [0.3389, 1.0], [0.381, 1.0],
      [0.4232, 1.0], [0.4654, 1.0], [0.5075, 1.0], [0.5512, 1.0], [0.5934, 1.0],
      [0.6355, 1.0], [0.6777, 1.0], [0.7199, 1.0], [0.762, 1.0], [0.8042, 1.0],
      [0.8464, 1.0], [0.8886, 0.9983], [0.9277, 0.9952], [0.9699, 0.9954], [0.9955, 0.9793], [1.0, 0.9445],
    ],
    comparison: [
      { method: 'Majority Baseline', accuracy: 0.9445, precisionClass1: 0.9445, recallClass1: 1.0000, macroF1: 0.4857, balancedAccuracy: 0.5000, rocAuc: 0.5000, threshold: '—' },
      { method: 'Deterministic (XGBoost)', accuracy: 0.9787, precisionClass1: 0.9822, recallClass1: 0.9955, macroF1: 0.8857, balancedAccuracy: 0.8439, rocAuc: 0.9889, threshold: '0.50' },
      { method: 'GNN v1 (Lexical + Syntactic)', accuracy: 0.9175, precisionClass1: 0.9840, recallClass1: 0.9277, macroF1: 0.7275, balancedAccuracy: 0.8357, rocAuc: 0.9449, threshold: '0.50' },
      { method: 'GNN v2 (GCN + AttnPool)', accuracy: 0.8947, precisionClass1: 0.9820, recallClass1: 0.9051, macroF1: 0.6864, balancedAccuracy: 0.8115, rocAuc: 0.9278, threshold: '0.50' },
      { method: 'Selected Fusion (Det. + GNN v1 stack)', accuracy: 0.9829, precisionClass1: 0.9866, recallClass1: 0.9955, macroF1: 0.9122, balancedAccuracy: 0.8824, rocAuc: 0.9905, threshold: '0.85', isSelected: true },
    ],
    caveat:
      'Known evaluation limitation: Class 1 (deep_ai_paraphrase) is 94.45% of validation (664/703), leaving only 39 human_original examples (minority recall 0.7692) after strict leakage filtering.',
  },
  biscope_ai_only: {
    task: 'biscope_ai_only',
    taskTitle: 'BiScope · AI Original vs AI Paraphrased',
    shortLabel: 'BiScope',
    cohortDescription: 'BiScope AI-only ai_original (249) vs ai_paraphrased (269) — no human class',
    nValidation: 518,
    class0Label: 'AI Orig',
    class0Count: 249,
    class1Label: 'AI Para',
    class1Count: 269,
    selectedModel: 'Deterministic + GNN v1 + GNN v2 (weighted)',
    fusionRule: 'weighted',
    fusionParameters: '0.30 Deterministic + 0.55 GNN v1 + 0.15 GNN v2',
    decisionThreshold: 0.5,
    selectedMetrics: {
      macroF1: 0.8262,
      accuracy: 0.8263,
      balancedAccuracy: 0.8281,
      precisionClass1: 0.8714,
      recallClass1: 0.7807,
      recallClass0: 0.8755,
      rocAuc: 0.9027,
      prAuc: 0.9196,
    },
    confusionMatrix: [
      [218, 31],
      [59, 210],
    ],
    rocCurve: [
      [0.0, 0.0], [0.0, 0.0781], [0.0, 0.1524], [0.0, 0.2305], [0.004, 0.3048],
      [0.008, 0.3792], [0.012, 0.4498], [0.0161, 0.5242], [0.0321, 0.5874], [0.0522, 0.6431],
      [0.0803, 0.6952], [0.1044, 0.7509], [0.1365, 0.7993], [0.1807, 0.8327], [0.245, 0.8513],
      [0.2932, 0.8848], [0.3574, 0.9033], [0.4096, 0.9294], [0.4779, 0.9442], [0.5422, 0.9628],
      [0.6145, 0.9703], [0.6867, 0.9814], [0.7631, 0.9888], [0.8394, 0.9963], [0.9157, 1.0], [1.0, 1.0],
    ],
    prCurve: [
      [0.0, 1.0], [0.0781, 1.0], [0.1524, 1.0], [0.2305, 1.0], [0.3048, 0.988],
      [0.3792, 0.9808], [0.4498, 0.9758], [0.5242, 0.9724], [0.5874, 0.9518], [0.6431, 0.9301],
      [0.6952, 0.9034], [0.7509, 0.886], [0.7993, 0.8635], [0.8327, 0.8327], [0.8513, 0.7897],
      [0.8848, 0.7653], [0.9033, 0.7319], [0.9294, 0.7102], [0.9442, 0.681], [0.9628, 0.6574],
      [0.9703, 0.6304], [0.9814, 0.6069], [0.9888, 0.5833], [0.9963, 0.5618], [1.0, 0.5412], [1.0, 0.5193],
    ],
    comparison: [
      { method: 'Majority Baseline', accuracy: 0.5193, precisionClass1: 0.5193, recallClass1: 1.0000, macroF1: 0.3418, balancedAccuracy: 0.5000, rocAuc: 0.5000, threshold: '—' },
      { method: 'Deterministic (XGBoost)', accuracy: 0.7876, precisionClass1: 0.8069, recallClass1: 0.7770, macroF1: 0.7876, balancedAccuracy: 0.7881, rocAuc: 0.8726, threshold: '0.50' },
      { method: 'GNN v1 (Lexical + Syntactic)', accuracy: 0.8127, precisionClass1: 0.8739, recallClass1: 0.7472, macroF1: 0.8125, balancedAccuracy: 0.8154, rocAuc: 0.8884, threshold: '0.50' },
      { method: 'GNN v2 (GCN + AttnPool)', accuracy: 0.8089, precisionClass1: 0.8295, recallClass1: 0.7955, macroF1: 0.8088, balancedAccuracy: 0.8094, rocAuc: 0.8851, threshold: '0.50' },
      { method: 'Selected Fusion (Det. + v1 + v2)', accuracy: 0.8263, precisionClass1: 0.8714, recallClass1: 0.7807, macroF1: 0.8262, balancedAccuracy: 0.8281, rocAuc: 0.9027, threshold: '0.50', isSelected: true },
    ],
    caveat:
      'Both GNN v1 (0.8125) and GNN v2 (0.8088) exceed deterministic (0.7876) on BiScope; paraphrase-family links are unavailable in BiScope exports.',
  },
}

export const TASK_ORDER: TaskName[] = ['task1', 'task2', 'task5', 'biscope_ai_only']

export function getTaskPerformance(task: TaskName): TaskValidationPerformance {
  return TASK_VALIDATION_PERFORMANCE[task]
}

