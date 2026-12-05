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

export interface PredictResponse {
  status: 'ok' | 'unavailable' | 'error'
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
  id?: string | null
}

export interface ApiTaskInfo {
  task: TaskName
  classes: string[]
  positive_class: string
  available: boolean
  fusion: FusionInfo
  missing_artifacts: string[]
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
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      ...init,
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
