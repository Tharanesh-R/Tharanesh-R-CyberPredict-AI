import type {
  DatasetsResponse,
  DemoEvent,
  DetectFlowResponse,
  DetectionSamplesResponse,
  ExplainabilityResponse,
  ExplainFlowResponse,
  ForecastArch,
  ForecastProtocol,
  ForecastResponse,
  HealthResponse,
  LabConfig,
  LiveAlertsResponse,
  LiveForecastReadiness,
  LiveInterfacesResponse,
  LiveLogEntry,
  LiveMitreResponse,
  LiveStatusSnapshot,
  MitreAllResponse,
  MitreStageMappingResponse,
  ModelMetricsResponse,
  OverviewResponse,
  PreprocessStatusResponse,
  RuleConfig,
  TrafficTimelineResponse,
  TrainInfoResponse,
  UploadDatasetResponse,
} from '../types/api';

const API_BASE = '/api';
const DEFAULT_TIMEOUT_MS = 15000;

export class ApiError extends Error {
  status: number;
  detail: string;
  endpoint: string;

  constructor(status: number, detail: string, endpoint: string) {
    super(status > 0 ? `API ${status} (${endpoint}): ${detail}` : `Network error (${endpoint}): ${detail}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.endpoint = endpoint;
  }
}

export async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const text = await res.text();
    if (!text) return res.statusText || 'Request failed';
    try {
      const json = JSON.parse(text);
      if (typeof json?.detail === 'string') return json.detail;
      if (Array.isArray(json?.detail)) {
        return json.detail
          .map((d: any) => `${(d.loc || []).join('.')}: ${d.msg || 'invalid'}`)
          .join('; ');
      }
      if (typeof json?.message === 'string') return json.message;
    } catch {
      // plain text response
    }
    return text.slice(0, 300);
  } catch {
    return res.statusText || 'Request failed';
  }
}

async function fetchJson<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number }
): Promise<T> {
  const { timeoutMs = DEFAULT_TIMEOUT_MS, ...rest } = init || {};
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);

  // Merge caller signal if provided
  if (rest.signal) {
    if (rest.signal.aborted) {
      controller.abort();
    } else {
      rest.signal.addEventListener('abort', () => controller.abort(), { once: true });
    }
  }

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...rest,
      signal: controller.signal,
    });
    if (!res.ok) {
      const detail = await parseErrorDetail(res);
      throw new ApiError(res.status, detail, path);
    }
    return (await res.json()) as T;
  } catch (err: any) {
    if (err instanceof ApiError) throw err;
    if (err?.name === 'AbortError') {
      throw new ApiError(0, `Request timed out after ${Math.round(timeoutMs / 1000)}s`, path);
    }
    throw new ApiError(0, err?.message || 'Backend unreachable', path);
  } finally {
    globalThis.clearTimeout(timer);
  }
}

export function buildQuery(params: Record<string, string | number | undefined>): string {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([key, val]) => {
    if (val !== undefined && val !== '') {
      qs.set(key, String(val));
    }
  });
  const q = qs.toString();
  return q ? `?${q}` : '';
}

export const api = {
  // System & Overview
  health: () => fetchJson<HealthResponse>('/health', { timeoutMs: 8000 }),
  overview: () => fetchJson<OverviewResponse>('/overview'),

  // Datasets
  datasets: () => fetchJson<DatasetsResponse>('/datasets'),
  preprocessStatus: () =>
    fetchJson<PreprocessStatusResponse>('/preprocess', { method: 'POST' }),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return fetchJson<UploadDatasetResponse>('/datasets/upload', {
      method: 'POST',
      body: fd,
      timeoutMs: 60000,
    });
  },
  inspectDataset: (name: string) =>
    fetchJson<Record<string, any>>('/datasets/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),

  // Traffic & Historical
  trafficTimeline: (params?: {
    day_index?: number;
    session_id?: number;
    downsample?: number;
  }) =>
    fetchJson<TrafficTimelineResponse>(
      `/traffic/timeline${buildQuery({
        day_index: params?.day_index,
        session_id: params?.session_id,
        downsample: params?.downsample,
      })}`
    ),

  // Detection
  detectionSamples: (stage?: string, limit = 40) =>
    fetchJson<DetectionSamplesResponse>(
      `/detection/samples${buildQuery({ stage, limit })}`
    ),
  detectFlow: (sample_index: number, dataset: 'cicids2017' | 'ton_iot' = 'cicids2017') =>
    fetchJson<DetectFlowResponse>('/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_index, dataset }),
    }),

  // Forecasting & Benchmarks
  forecast: (params?: {
    window_index?: number;
    arch?: ForecastArch | '';
    protocol?: ForecastProtocol;
  }) =>
    fetchJson<ForecastResponse>(
      `/forecast${buildQuery({
        window_index: params?.window_index,
        arch: params?.arch || undefined,
        protocol: params?.protocol,
      })}`
    ),
  demoEvents: () => fetchJson<{ events: DemoEvent[] }>('/forecast/demo-events'),
  modelMetrics: () => fetchJson<ModelMetricsResponse>('/models/metrics'),
  triggerTrainInfo: (target = 'verify') =>
    fetchJson<TrainInfoResponse>('/models/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target, confirm_cpu_run: false }),
    }),

  // Explainability (SHAP)
  explainability: () => fetchJson<ExplainabilityResponse>('/explainability'),
  explainFlow: (sample_index: number) =>
    fetchJson<ExplainFlowResponse>('/explainability/flow', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_index }),
      timeoutMs: 30000,
    }),

  // MITRE ATT&CK
  mitreAll: () => fetchJson<MitreAllResponse>('/mitre'),
  mitreMap: (stage: string, probability: number, indicators?: Record<string, number>) =>
    fetchJson<MitreStageMappingResponse>('/mitre/map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stage, probability, indicators }),
    }),

  // Live Monitoring (Tharanesh module)
  liveInterfaces: () => fetchJson<LiveInterfacesResponse>('/live/interfaces'),
  liveStatus: () => fetchJson<LiveStatusSnapshot>('/live/status', { timeoutMs: 8000 }),
  liveAlerts: () => fetchJson<LiveAlertsResponse>('/live/alerts'),
  liveRules: () => fetchJson<{ config: RuleConfig }>('/live/rules'),
  updateLiveRules: (rules: RuleConfig) =>
    fetchJson<{ status: string; config: RuleConfig }>('/live/rules', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(rules),
    }),
  liveConfig: () =>
    fetchJson<{ config: LabConfig; anomaly_detection: Record<string, any> }>('/live/config'),
  updateLiveConfig: (config: Partial<LabConfig>) =>
    fetchJson<{ status: string; config: LabConfig }>('/live/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),
  liveAnomalyStatus: () => fetchJson<Record<string, any>>('/live/anomaly/status'),
  liveStart: (interfaceName: string, rolling_window_s: number, target_ip?: string) =>
    fetchJson<LiveStatusSnapshot>('/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        interface: interfaceName,
        rolling_window_s,
        ...(target_ip ? { target_ip } : {}),
      }),
    }),
  liveStop: () => fetchJson<LiveStatusSnapshot>('/live/stop', { method: 'POST' }),
  liveReset: () => fetchJson<LiveStatusSnapshot>('/live/reset', { method: 'POST' }),
  liveLogs: (limit = 100) =>
    fetchJson<{ logs: LiveLogEntry[] }>(`/live/logs${buildQuery({ limit })}`),
  liveMitre: () => fetchJson<LiveMitreResponse>('/live/mitre'),
  liveForecastReadiness: () =>
    fetchJson<LiveForecastReadiness>('/live/forecast-readiness'),
  liveHealth: () => fetchJson<Record<string, any>>('/live/health'),

  // Adaptive Defence, Intelligence, Drift & Autonomous Learning
  attacksSummary: (window = '15m') =>
    fetchJson<Record<string, any>>(`/attacks/summary${buildQuery({ window })}`),
  attacksFrequency: (window = '1h', bucket_seconds = 60) =>
    fetchJson<Record<string, any>>(`/attacks/frequency${buildQuery({ window, bucket_seconds })}`),
  attacksPatterns: (limit = 50) =>
    fetchJson<Record<string, any>>(`/attacks/patterns${buildQuery({ limit })}`),
  attacksUnknown: (limit = 100) =>
    fetchJson<Record<string, any>>(`/attacks/unknown${buildQuery({ limit })}`),
  attacksEvents: (params?: { limit?: number; state?: string; severity?: string }) =>
    fetchJson<Record<string, any>>(
      `/attacks/events${buildQuery({
        limit: params?.limit ?? 100,
        state: params?.state,
        severity: params?.severity,
      })}`
    ),
  driftStatus: () => fetchJson<Record<string, any>>('/drift/status'),
  driftHistory: (limit = 50) => fetchJson<Record<string, any>>(`/drift/history${buildQuery({ limit })}`),
  driftEvaluate: () => fetchJson<Record<string, any>>('/drift/evaluate', { method: 'POST' }),
  forecastAdvanced: (protocol = 'cross_day') =>
    fetchJson<Record<string, any>>(`/forecast/advanced${buildQuery({ protocol })}`),
  learningStatus: () => fetchJson<Record<string, any>>('/learning/status'),
  learningSamples: (verification_status?: string, limit = 100) =>
    fetchJson<Record<string, any>>(
      `/learning/samples${buildQuery({ verification_status, limit })}`
    ),
  verifyLearningSample: (
    sample_id: string,
    body: { verification_status: string; label: string; provenance: string }
  ) =>
    fetchJson<Record<string, any>>(`/learning/samples/${encodeURIComponent(sample_id)}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  startLearningTrain: (dataset_id = 'cicids2017', auto_promote = false) =>
    fetchJson<Record<string, any>>('/learning/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id, auto_promote }),
      timeoutMs: 30000,
    }),
  modelsProduction: () => fetchJson<Record<string, any>>('/models/production'),
  modelsCompare: () => fetchJson<Record<string, any>>('/models/compare'),
  modelsDeployments: (limit = 50) =>
    fetchJson<Record<string, any>>(`/models/deployments${buildQuery({ limit })}`),
  promoteModel: (model_id: string) =>
    fetchJson<Record<string, any>>(`/models/promote/${encodeURIComponent(model_id)}`, { method: 'POST' }),
  rollbackModel: (reason = 'Operator rollback') =>
    fetchJson<Record<string, any>>('/models/rollback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reason }),
    }),
  auditLogs: (limit = 60) => fetchJson<Record<string, any>>(`/audit/logs${buildQuery({ limit })}`),
  backupStorage: () => fetchJson<Record<string, any>>('/storage/backup', { method: 'POST' }),
  explainabilityStability: () => fetchJson<Record<string, any>>('/explainability/stability'),
};

// Re-export formatting helpers so existing imports stay compatible
export { fmtNum, fmtPct, fmtRatio, fmtBytes, riskBadgeClass, shortTs } from './formatters';
