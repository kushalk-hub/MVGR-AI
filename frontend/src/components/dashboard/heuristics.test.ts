import { describe, expect, it } from 'vitest'
import type { PredictResponse } from '../../lib/api'
import { rowFromAnalysis, toResult } from './heuristics'

function response(): PredictResponse {
  return {
    status: 'ok',
    task: 'task2',
    classes: ['human_produced_paraphrase', 'ai_produced_paraphrase'],
    positive_class: 'ai_produced_paraphrase',
    label: 'ai_produced_paraphrase',
    predicted_class: 'ai_produced_paraphrase',
    probabilities: { human_produced_paraphrase: 0.12, ai_produced_paraphrase: 0.88 },
    probability: 0.88,
    family_probabilities: null,
    architecture: 'multi',
    fusion: null,
    reason: '',
    missing_artifacts: [],
    artifacts: [],
    timing_ms: 12.5,
    graphs: null,
    graph_reason: null,
    evidence: null,
    evidence_reason: null,
    word_count: 19,
    minimum_supported_words: 16,
    id: null,
  } as unknown as PredictResponse
}

describe('backend prediction -> dashboard result mapping', () => {
  it('maps the backend positive-class probability to a percentage result', () => {
    const result = toResult(response())

    expect(result.model?.status).toBe('ok')
    expect(result.label).toBe('ai_produced_paraphrase')
    expect(result.score).toBe(88)
    expect(result.views).toEqual([
      ['human produced paraphrase', 12],
      ['ai produced paraphrase', 88],
    ])
  })

  it('maps an insufficient-evidence prediction to an honest label', () => {
    const out = response()
    out.status = 'insufficient_evidence'
    out.label = null

    const result = toResult(out)
    expect(result.label).toBe('Insufficient Evidence')
  })

  it('converts a persisted analysis detail into a stable history row', () => {
    const row = rowFromAnalysis({
      id: 'AN-2026-ABC123XYZ',
      created_at: new Date().toISOString(),
      task: 'task2',
      status: 'ok',
      processing_status: 'ok',
      label: 'ai_produced_paraphrase',
      positive_class: 'ai_produced_paraphrase',
      probability: 0.88,
      word_count: 19,
      preview: 'The rapid advancement…',
      text_sha256: 'x'.repeat(64),
      has_graph: true,
      has_evidence: true,
      graph_reason: null,
      evidence_reason: null,
      text: 'The rapid advancement of artificial intelligence has transformed the modern landscape.',
      prediction: response(),
      graphs: [],
      evidence: null,
    })

    expect(row.id).toBe('AN-2026-ABC123XYZ')
    expect(row.isDemo).toBe(false)
    expect(row.graph).toBe(false)
  })
})
