const API_BASE = '/api';

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<any>('/health'),
  overview: () => fetchJson<any>('/overview'),
  datasets: () => fetchJson<any>('/datasets'),
  preprocessStatus: () =>
    fetchJson<any>('/preprocess', { method: 'POST' }),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return fetchJson<any>('/datasets/upload', { method: 'POST', body: fd });
  },
  trafficTimeline: (params?: { day_index?: number; session_id?: number; downsample?: number }) => {
    const qs = new URLSearchParams();
    if (params?.day_index !== undefined) qs.set('day_index', String(params.day_index));
    if (params?.session_id !== undefined) qs.set('session_id', String(params.session_id));
    if (params?.downsample !== undefined) qs.set('downsample', String(params.downsample));
    const q = qs.toString();
    return fetchJson<any>(`/traffic/timeline${q ? `?${q}` : ''}`);
  },
  detectionSamples: (stage?: string, limit = 40) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (stage) qs.set('stage', stage);
    return fetchJson<any>(`/detection/samples?${qs.toString()}`);
  },
  detectFlow: (sample_index: number) =>
    fetchJson<any>('/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_index, dataset: 'cicids2017' }),
    }),
  forecast: (params?: { window_index?: number; arch?: string; protocol?: string }) => {
    const qs = new URLSearchParams();
    if (params?.window_index !== undefined) qs.set('window_index', String(params.window_index));
    if (params?.arch) qs.set('arch', params.arch);
    if (params?.protocol) qs.set('protocol', params.protocol);
    const q = qs.toString();
    return fetchJson<any>(`/forecast${q ? `?${q}` : ''}`);
  },
  demoEvents: () => fetchJson<any>('/forecast/demo-events'),
  modelMetrics: () => fetchJson<any>('/models/metrics'),
  explainability: () => fetchJson<any>('/explainability'),
  explainFlow: (sample_index: number) =>
    fetchJson<any>('/explainability/flow', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_index }),
    }),
  mitreAll: () => fetchJson<any>('/mitre'),
  mitreMap: (stage: string, probability: number, indicators?: Record<string, number>) =>
    fetchJson<any>('/mitre/map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stage, probability, indicators }),
    }),
  triggerTrainInfo: (target = 'verify') =>
    fetchJson<any>('/models/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target, confirm_cpu_run: false }),
    }),
  liveInterfaces: () => fetchJson<any>('/live/interfaces'),
  liveStatus: () => fetchJson<any>('/live/status'),
  liveAlerts: () => fetchJson<any>('/live/alerts'),
  liveRules: () => fetchJson<any>('/live/rules'),
  updateLiveRules: (rules: Record<string, any>) =>
    fetchJson<any>('/live/rules', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(rules),
    }),
  liveConfig: () => fetchJson<any>('/live/config'),
  updateLiveConfig: (config: Record<string, any>) =>
    fetchJson<any>('/live/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),
  liveAnomalyStatus: () => fetchJson<any>('/live/anomaly/status'),
  liveStart: (interfaceName: string, rolling_window_s: number, target_ip?: string) =>
    fetchJson<any>('/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        interface: interfaceName,
        rolling_window_s,
        ...(target_ip ? { target_ip } : {}),
      }),
    }),
  liveStop: () => fetchJson<any>('/live/stop', { method: 'POST' }),
  liveReset: () => fetchJson<any>('/live/reset', { method: 'POST' }),
  liveLogs: (limit = 100) => fetchJson<any>(`/live/logs?limit=${limit}`),
  liveMitre: () => fetchJson<any>('/live/mitre'),
  liveForecastReadiness: () => fetchJson<any>('/live/forecast-readiness'),
};

export function riskBadgeClass(level: string): string {
  switch ((level || '').toUpperCase()) {
    case 'CRITICAL':
      return 'badge badge-crit';
    case 'HIGH':
      return 'badge badge-high';
    case 'ELEVATED':
      return 'badge badge-warn';
    default:
      return 'badge badge-ok';
  }
}

export function fmtNum(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function shortTs(ts: string | null | undefined): string {
  if (!ts) return '—';
  return ts.replace('T', ' ').slice(5, 16);
}
