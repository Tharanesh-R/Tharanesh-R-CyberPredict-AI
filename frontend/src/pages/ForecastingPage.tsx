import React, { useCallback, useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  BarChart,
  Legend,
} from 'recharts';
import { api } from '../services/api';
import { fmtPct, shortTs } from '../services/formatters';
import type {
  DemoEvent,
  ForecastArch,
  ForecastProtocol,
  ForecastResponse,
  LiveForecastReadiness,
} from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { RiskBadge } from '../components/StatusBadge';
import { ChartTooltip } from '../components/ChartTooltip';
import { ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';
import { ProgressionPage } from './ProgressionPage';
import { ModelPerformancePage } from './ModelPerformancePage';

export const ForecastingPage: React.FC = () => {
  const [tab, setTab] = useState<'forecast' | 'progression' | 'benchmarks'>('forecast');
  const [events, setEvents] = useState<DemoEvent[]>([]);
  const [windowIndex, setWindowIndex] = useState<number | undefined>(undefined);
  const [arch, setArch] = useState<ForecastArch | ''>('');
  const [protocol, setProtocol] = useState<ForecastProtocol>('cross_day');
  const [data, setData] = useState<ForecastResponse | null>(null);
  const [readiness, setReadiness] = useState<LiveForecastReadiness | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.demoEvents().then((res) => setEvents(res.events || [])).catch(() => null);
    api.liveForecastReadiness().then(setReadiness).catch(() => null);
  }, []);

  const loadForecast = useCallback(() => {
    setLoading(true);
    setErr(null);
    api
      .forecast({ window_index: windowIndex, arch: arch || undefined, protocol })
      .then(setData)
      .catch((e) => setErr(e?.message || 'Temporal forecasting request failed'))
      .finally(() => setLoading(false));
  }, [windowIndex, arch, protocol]);

  useEffect(() => {
    if (tab !== 'forecast') return;
    loadForecast();
  }, [tab, loadForecast]);

  const combinedChart = data
    ? [
        ...data.history.map((h) => ({
          label: shortTs(h.timestamp),
          actual_ratio: h.attack_ratio,
          forecast_prob: null as number | null,
          forecast_intensity: null as number | null,
        })),
        ...data.forecast_steps.map((s) => ({
          label: `${s.step} (${shortTs(s.timestamp)})`,
          actual_ratio: s.actual_ratio,
          forecast_prob: s.attack_probability,
          forecast_intensity: s.forecast_intensity,
        })),
      ]
    : [];

  const readinessPct = readiness
    ? Math.min(
        100,
        Math.round(
          (readiness.available_live_minutes / Math.max(1, readiness.required_history_minutes)) * 100
        )
      )
    : 0;

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'forecast' ? 'active' : ''}`} onClick={() => setTab('forecast')}>
          GRU / LSTM / Transformer Forecast
        </button>
        <button className={`tab-btn ${tab === 'progression' ? 'active' : ''}`} onClick={() => setTab('progression')}>
          Attack Progression
        </button>
        <button className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`} onClick={() => setTab('benchmarks')}>
          Model Benchmarks &amp; Calibration
        </button>
      </div>

      {tab === 'progression' ? (
        <ProgressionPage />
      ) : tab === 'benchmarks' ? (
        <ModelPerformancePage />
      ) : (
        <>
          <div className="card">
            <div className="card-header" style={{ marginBottom: 10 }}>
              <div>
                <div className="card-title">
                  Future Attack-Risk Forecasting (15-min Context → Next 5 min)
                </div>
                <div className="card-sub">
                  Strict separation from current detections — probabilistic estimate from behavioral sequences only
                </div>
              </div>
              <div className="controls-row">
                <select
                  className="select"
                  value={protocol}
                  onChange={(e) => setProtocol(e.target.value as ForecastProtocol)}
                  aria-label="Forecast protocol"
                >
                  <option value="cross_day">Cross-Day (Unseen Friday)</option>
                  <option value="within_block">Within-Block (Stage Aware)</option>
                </select>
                <select
                  className="select"
                  value={arch}
                  onChange={(e) => setArch(e.target.value as ForecastArch | '')}
                  aria-label="Model architecture"
                >
                  <option value="">Auto (Best Val Model)</option>
                  <option value="gru">GRU World Model</option>
                  <option value="lstm">LSTM World Model</option>
                  <option value="transformer">Transformer Encoder</option>
                </select>
              </div>
            </div>

            {events.length > 0 && (
              <div className="controls-row">
                <span className="field-label">Historical Replay:</span>
                {events.map((ev) => (
                  <button
                    key={ev.window_index}
                    className={`btn btn-sm ${windowIndex === ev.window_index ? 'btn-primary' : ''}`}
                    onClick={() => setWindowIndex(ev.window_index)}
                  >
                    {ev.title}
                  </button>
                ))}
              </div>
            )}
          </div>

          {readiness && (
            <div className="card">
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 10,
                  flexWrap: 'wrap',
                  marginBottom: 8,
                }}
              >
                <div>
                  <span className="kpi-label">Live GRU Context Readiness</span>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 2 }}>
                    {readiness.reason}
                  </div>
                </div>
                <span className={readiness.ready_for_live_gru ? 'badge badge-ok' : 'badge badge-warn'}>
                  {readiness.available_live_minutes} / {readiness.required_history_minutes} min
                </span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${readinessPct}%`,
                    background: readiness.ready_for_live_gru ? 'var(--status-ok)' : 'var(--status-warn)',
                  }}
                />
              </div>
            </div>
          )}

          {err ? (
            <ErrorState title="Forecast inference failed" message={err} onRetry={loadForecast} />
          ) : loading || !data ? (
            <LoadingState message="Running PyTorch temporal world model inference..." />
          ) : (
            <>
              {data.sufficient_history === false && (
                <NoticeBanner variant="warn">
                  <strong>Partial Context:</strong> Only {data.history_available_minutes} /{' '}
                  {data.history_length_required} real prior minutes exist before this window; earliest
                  steps are padded for display only.
                </NoticeBanner>
              )}

              <div className="grid-4">
                <KpiCard
                  label="Model & Context"
                  value={data.model_arch.toUpperCase()}
                  valueSize={20}
                  valueColor="var(--accent-blue)"
                  foot={`T = ${data.temperature} · ${data.history_available_minutes ?? 15}/${data.history_length_required ?? 15}m history`}
                  tone="blue"
                />
                <KpiCard
                  label="Next-5m Risk Estimate"
                  value={fmtPct(data.summary.any_attack_nextK_probability)}
                  foot={<RiskBadge level={data.summary.overall_risk_level} />}
                  tone={data.summary.overall_risk_level === 'CRITICAL' ? 'crit' : data.summary.overall_risk_level === 'HIGH' ? 'high' : 'warn'}
                />
                <KpiCard
                  label="Current Window Stage"
                  value={data.current_state.active_stage}
                  valueSize={18}
                  foot={`${data.current_state.dominant_label} · ${shortTs(data.timestamp)}`}
                />
                <KpiCard
                  label="Peak Horizon Prob"
                  value={fmtPct(data.summary.peak_future_probability)}
                  valueColor={data.summary.peak_future_probability >= 0.5 ? '#f87171' : '#34d399'}
                  foot="Calibrated probability"
                  tone={data.summary.peak_future_probability >= 0.5 ? 'crit' : 'ok'}
                />
              </div>

              <div className="card">
                <div className="card-header">
                  <div>
                    <div className="card-title">
                      Historical Trend (L=15m) &amp; Multi-Step Risk Forecast (K=5m)
                    </div>
                    <div className="card-sub">
                      Ground-truth future ratios shown strictly for offline replay verification
                    </div>
                  </div>
                </div>
                <div style={{ width: '100%', height: 290 }}>
                  <ResponsiveContainer>
                    <ComposedChart data={combinedChart} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                      <XAxis dataKey="label" tick={{ fill: '#7c8ba4', fontSize: 10 }} minTickGap={18} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                      <Tooltip content={<ChartTooltip formatter={(v) => fmtPct(Number(v))} />} />
                      <Legend />
                      <ReferenceLine
                        x={shortTs(data.timestamp)}
                        stroke="#7c8ba4"
                        strokeDasharray="4 4"
                        label={{ value: 'NOW', fill: '#b4c0d3', fontSize: 10 }}
                      />
                      <Bar dataKey="actual_ratio" name="Actual Attack Ratio" fill="#334155" isAnimationActive={false} />
                      <Line
                        type="monotone"
                        dataKey="forecast_prob"
                        name="Forecast Risk Prob"
                        stroke="#38bdf8"
                        strokeWidth={2.4}
                        dot={{ r: 4 }}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="forecast_intensity"
                        name="Forecast Intensity"
                        stroke="#818cf8"
                        strokeWidth={1.8}
                        strokeDasharray="4 3"
                        dot={{ r: 3 }}
                        isAnimationActive={false}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-header">
                    <div className="card-title">Step-by-Step Horizon Forecast</div>
                  </div>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Step</th>
                          <th className="text-right">Cal. Prob</th>
                          <th className="text-right">Raw</th>
                          <th>Level</th>
                          <th className="text-right">Intensity</th>
                          <th>Pred Stage</th>
                          <th>Replay Actual</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.forecast_steps.map((s) => (
                          <tr key={s.step}>
                            <td className="mono">{s.step}</td>
                            <td className="text-right mono" style={{ fontWeight: 600 }}>
                              {fmtPct(s.attack_probability)}
                            </td>
                            <td className="text-right mono text-muted">
                              {fmtPct(s.uncalibrated_probability)}
                            </td>
                            <td>
                              <RiskBadge level={s.risk_level} />
                            </td>
                            <td className="text-right mono">{fmtPct(s.forecast_intensity)}</td>
                            <td>{s.predicted_stage}</td>
                            <td className="mono" style={{ fontSize: 11.5 }}>
                              {s.actual_attack === null
                                ? '—'
                                : `${s.actual_attack ? 'ATK' : 'BEN'} (${s.actual_stage})`}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <div>
                      <div className="card-title">Temporal Attention Weights</div>
                      <div className="card-sub">
                        Historical minutes contributing most to this forecast
                      </div>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 225 }}>
                    <ResponsiveContainer>
                      <BarChart data={data.temporal_attention} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                        <XAxis
                          dataKey="offset_min"
                          tickFormatter={(v) => `${v}m`}
                          tick={{ fill: '#7c8ba4', fontSize: 10 }}
                        />
                        <YAxis tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                        <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(4)} />} />
                        <Bar dataKey="weight" name="Attention Weight" fill="#38bdf8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <NoticeBanner variant="info">{data.caveat}</NoticeBanner>
            </>
          )}
        </>
      )}
    </div>
  );
};
