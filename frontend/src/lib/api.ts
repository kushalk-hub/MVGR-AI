export type TaskName = 'task1' | 'task2' | 'task5' | 'biscope_ai_only'

export interface FusionInfo {
  candidate: string
  rule: string
  families: string[]
  weights: number[]
  threshold: number
  stack_coef?: number[] | null
  stack_intercept?: number | null
}

export interface ArtifactStatus {
  name: string
  path: string
  role: string
  present: boolean
  compatible: boolean
  note: string
}

export interface EvidenceFeature {
  name: string
  label: string
  value: number | null
}

export interface EvidenceFeatureGroup {
  name: string
  description: string
  status: string
  reason: string
  features: EvidenceFeature[]
}

export interface ReferenceIndexInfo {
  label: string
  status: string
  reason: string
}

export interface FingerprintEvidence {
  status: string
  sha256: string
  sha256_note: string
  hash_algorithm: string
  characters: number
  words: number
  sentences: number
  groups: EvidenceFeatureGroup[]
  reference_index: ReferenceIndexInfo
}

export interface WatermarkFeatureExtraction {
  status: string
  provider: string
  reason: string
  features: EvidenceFeature[]
}

export interface WatermarkDetection {
  status: string
  provider: string
  detected: boolean | null
  confidence: number | null
  key_configured: boolean
  details: string
  note: string
}

export interface WatermarkEvidence {
  feature_extraction: WatermarkFeatureExtraction
  detection: WatermarkDetection
  thresholds: Record<string, number>
}

export interface EvidenceSummary {
  fingerprint: FingerprintEvidence
  watermark: WatermarkEvidence
  limitations: string[]
}

export interface AnalysisSummary {
  id: string
  created_at: string
  task: string
  status: string
  processing_status: string
  label: string | null
  positive_class: string
  probability: number | null
  word_count: number | null
  preview: string
  text_sha256: string
  has_graph: boolean
  has_evidence: boolean
  graph_reason: string | null
  evidence_reason: string | null
}

export interface AnalysisDetail extends AnalysisSummary {
  text: string
  prediction: PredictResponse
  graphs: GraphView[]
  evidence: EvidenceSummary | null
}

export interface AnalysisListResponse {
  items: AnalysisDetail[]
  total: number
}

export interface AnalysisGraphResponse {
  analysis_id: string
  graphs: GraphView[]
  reason: string | null
}

export interface AnalysisEvidenceResponse {
  analysis_id: string
  evidence: EvidenceSummary | null
  reason: string | null
}

export interface DeleteAnalysisResponse {
  deleted: boolean
  id: string
}
export interface PredictResponse {
  status: 'ok' | 'unavailable' | 'error' | 'insufficient_evidence'
  task: TaskName | string
  classes: string[]
  positive_class: string
  label: string | null
  predicted_class: string | null
  probabilities: Record<string, number> | null
  probability: number | null
  family_probabilities: Record<string, number> | null
  architecture: string | null
  fusion: FusionInfo | null
  reason: string
  missing_artifacts: string[]
  artifacts: ArtifactStatus[]
  timing_ms: number | null
  graphs: GraphView[] | null
  graph_reason: string | null
  evidence: EvidenceSummary | null
  evidence_reason: string | null
  word_count: number | null
  minimum_supported_words: number | null
  id?: string | null
}

export interface GraphNode {
  node_id: number
  token: string
  node_type: string
  position: number
  sentence_index: number
  is_stopword: boolean
  pos?: string | null
}

export interface GraphEdge {
  source: number
  target: number
  edge_type: string
  weight: number
  directed: boolean
  distance: number
  dependency?: string | null
  sentence_index?: number | null
}

export interface GraphView {
  view: string
  graph_spec_version: string
  nodes: GraphNode[]
  edges: GraphEdge[]
  empty: boolean
  truncated: boolean
}

export interface ApiTaskInfo {
  task: TaskName
  classes: string[]
  positive_class: string
  available: boolean
  fusion: FusionInfo
  missing_artifacts: string[]
}

export interface ApiHealthResponse {
  status: 'ok' | 'degraded'
  inference_enabled: boolean
  model_available: boolean
  tasks_available: number
  tasks: string[]
  reason: string
}

export interface ApiModelsResponse {
  inference_enabled: boolean
  model_available: boolean
  tasks: ApiTaskInfo[]
  reason: string
}

const BASE = '/api'

export class ApiError extends Error {
  status?: number

  constructor(message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const messages = detail.map((entry) => {
      if (entry && typeof entry === 'object') {
        const loc = (entry as { loc?: unknown[] }).loc
        const msg = (entry as { msg?: unknown }).msg
        const path = Array.isArray(loc) ? loc.filter((part) => part !== 'body').join('.') : ''
        if (typeof msg === 'string') return path ? `${path}: ${msg}` : msg
      }
      return String(entry)
    })
    return messages.join('; ')
  }
  return ''
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(BASE + path, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
        ...((init?.headers as Record<string, string> | undefined) ?? {}),
      },
    })
  } catch {
    throw new ApiError('Backend unavailable. Start the API and try again.')
  }
  const raw = await response.text()
  let body: unknown = null
  if (raw) {
    try {
      body = JSON.parse(raw)
    } catch {
      throw new ApiError('The API returned a non-JSON response.', response.status)
    }
  }
  if (!response.ok) {
    const formatted =
      body && typeof body === 'object' && 'detail' in body
        ? formatDetail((body as { detail: unknown }).detail)
        : ''
    const detail = formatted || `Request failed with status ${response.status}.`
    throw new ApiError(detail, response.status)
  }
  return body as T
}

export function predictText(
  text: string,
  task: TaskName,
  model = 'multi',
  signal?: AbortSignal,
): Promise<PredictResponse> {
  return request<PredictResponse>('/predict', {
    method: 'POST',
    body: JSON.stringify({ text, task, model }),
    signal,
  })
}

export function predictBatch(
  items: { id?: string; text: string; task: TaskName }[],
  model = 'multi',
  signal?: AbortSignal,
): Promise<{ results: PredictResponse[] }> {
  return request<{ results: PredictResponse[] }>('/predict/batch', {
    method: 'POST',
    body: JSON.stringify({ items, model }),
    signal,
  })
}

export function fetchModels(signal?: AbortSignal): Promise<ApiModelsResponse> {
  return request<ApiModelsResponse>('/models', { signal })
}

export function fetchHealth(signal?: AbortSignal): Promise<ApiHealthResponse> {
  return request<ApiHealthResponse>('/health', { signal })
}

export function createAnalysis(
  text: string,
  task: TaskName,
  model = 'multi',
  signal?: AbortSignal,
): Promise<AnalysisDetail> {
  return request<AnalysisDetail>('/analyses', {
    method: 'POST',
    body: JSON.stringify({ text, task, model }),
    signal,
  })
}

export function listAnalyses(
  limit = 25,
  offset = 0,
  signal?: AbortSignal,
): Promise<AnalysisListResponse> {
  return request<AnalysisListResponse>(
    `/analyses?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(offset)}`,
    { signal },
  )
}

export function getAnalysis(id: string, signal?: AbortSignal): Promise<AnalysisDetail> {
  return request<AnalysisDetail>(`/analyses/${encodeURIComponent(id)}`, { signal })
}

export function getAnalysisGraph(
  id: string,
  signal?: AbortSignal,
): Promise<AnalysisGraphResponse> {
  return request<AnalysisGraphResponse>(`/analyses/${encodeURIComponent(id)}/graph`, {
    signal,
  })
}

export function getAnalysisEvidence(
  id: string,
  signal?: AbortSignal,
): Promise<AnalysisEvidenceResponse> {
  return request<AnalysisEvidenceResponse>(`/analyses/${encodeURIComponent(id)}/evidence`, {
    signal,
  })
}

export function deleteAnalysis(
  id: string,
  adminToken: string,
  signal?: AbortSignal,
): Promise<DeleteAnalysisResponse> {
  return request<DeleteAnalysisResponse>(`/analyses/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: { 'X-Admin-Token': adminToken },
    signal,
  })
}

