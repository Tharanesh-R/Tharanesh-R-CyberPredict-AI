import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError, buildQuery, parseErrorDetail } from '../services/api';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('buildQuery', () => {
  it('omits undefined and empty values', () => {
    expect(buildQuery({ day_index: 4, session_id: undefined, stage: '' })).toBe('?day_index=4');
    expect(buildQuery({})).toBe('');
  });
});

describe('parseErrorDetail', () => {
  it('extracts FastAPI string detail', async () => {
    const res = new Response(JSON.stringify({ detail: 'Public IP not allowed' }), { status: 400 });
    expect(await parseErrorDetail(res)).toBe('Public IP not allowed');
  });

  it('formats Pydantic validation error lists', async () => {
    const res = new Response(
      JSON.stringify({
        detail: [{ loc: ['body', 'port_scan_min_ports'], msg: 'ensure this value is >= 2' }],
      }),
      { status: 422 }
    );
    expect(await parseErrorDetail(res)).toBe('body.port_scan_min_ports: ensure this value is >= 2');
  });
});

describe('api client', () => {
  it('calls the expected endpoint path and returns parsed JSON', async () => {
    const mockFetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ status: 'ok', offline_ready: true }), { status: 200 })
    );
    const res = await api.health();
    expect(mockFetch).toHaveBeenCalledWith('/api/health', expect.objectContaining({ signal: expect.any(AbortSignal) }));
    expect(res.status).toBe('ok');
  });

  it('raises typed ApiError on HTTP 503', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: 'Trained detector missing' }), { status: 503 })
    );
    await expect(api.detectFlow(0)).rejects.toThrow(ApiError);
  });

  it('sends POST payload to /api/explainability/flow', async () => {
    const mockFetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ model_name: 'XGBoost', predicted_attack_prob: 0.9, predicted_label: 'ATTACK', base_value: 0.1, top_contributions: [] }), { status: 200 })
    );
    await api.explainFlow(42);
    expect(mockFetch).toHaveBeenCalledWith(
      '/api/explainability/flow',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ sample_index: 42 }),
      })
    );
  });
});
