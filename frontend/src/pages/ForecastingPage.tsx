import React, { useEffect, useState } from 'react';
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
} from 'recharts';
import { api, fmtPct, riskBadgeClass, shortTs } from '../services/api';
import { ProgressionPage } from './ProgressionPage';

export const ForecastingPage: React.FC = () => {
  const [tab, setTab] = useState<'forecast' | 'progression'>('forecast');
  const [events, setEvents] = useState<any[]>([]);
  const [windowIndex, setWindowIndex] = useState<number | undefined>(undefined);
  const [arch, setArch] = useState<string>('');
  const [protocol, setProtocol] = useState<string>('cross_day');
  const [data, setData] = useState<any>(null);
  const [readiness, setReadiness] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.demoEvents().then((res) => setEvents(res.events || []));
    api.liveForecastReadiness().then(setReadiness).catch(() => null);
  }, []);

  useEffect(() => {
    if (tab !== 'forecast') return;
    setLoading(true);
    api
      .forecast({ window_index: windowIndex, arch: arch || undefined, protocol })
      .then(setData)
      .finally(() => setLoading(false));
  }, [tab, windowIndex, arch, protocol]);

  const combinedChart = data
    ? [
        ...data.history.map((h: any) => ({
          label: shortTs(h.timestamp),
          actual_ratio: h.attack_ratio,
          forecast_prob: null,
          forecast_intensity: null,
        })),
        ...data.forecast_steps.map((s: any) => ({
          label: `${s.step} (${shortTs(s.timestamp)})`,
          actual_ratio: s.actual_ratio,
          forecast_prob: s.attack_probability,
          forecast_intensity: s.forecast_intensity,
        })),
      ]
    : [];

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'forecast' ? 'active' : ''}`} onClick={() => setTab('forecast')}>
          GRU Risk Forecast
        </button>
        <button className={`tab-btn ${tab === 'progression' ? 'active' : ''}`} onClick={() => setTab('progression')}>
          Attack Progression
        </button>
      </div>

      {tab === 'progression' ? (
        <ProgressionPage />
      ) : (
        <>
          <div className="card">
            <div className="card-header" style={{ marginBottom: 10 }}>
              <div>
                <div className="card-title">Future Attack-Risk Forecasting (15-min Context → Next 5 min)</div>
                <div className="card-sub">Separate from current detections — probabilistic estimate only, never a guarantee of a future attack</div>
              </div>
              <div className="controls-row">
                <select className="select" value={protocol} onChange={(e) => setProtocol(e.target.value)}>
                  <option value="cross_day">Cross-Day (Unseen Friday)</option>
                  <option value="within_block">Within-Block (Stage Aware)</option>
                </select>
                <select className="select" value={arch} onChange={(e) => setArch(e.target.value)}>
                  <option value="">Auto (Best Val Model)</option>
                  <option value="gru">GRU World Model</option>
                  <option value="lstm">LSTM World Model</option>
                  <option value="transformer">Transformer Encoder</option>
                </select>
              </div>
            </div>
            <div className="controls-row">
              <span className="field-label">Historical Replay:</span>
              {events.map((ev) => (
                <button
                  key={ev.window_index}
                  className={`btn ${windowIndex === ev.window_index ? 'btn-primary' : ''}`}
                  onClick={() => setWindowIndex(ev.window_index)}
                >
                  {ev.title}
                </button>
              ))}
            </div>
          </div>

          {readiness && (
            <div className={`notice ${readiness.ready_for_live_gru ? 'notice-info' : ''}`}>
              <div>
                <strong>Live GRU Context Status:</strong> {readiness.available_live_minutes} / {readiness.required_history_minutes} live minute windows collected.{' '}
                {readiness.reason}
              </div>
            </div>
          )}

          {loading || !data ? (
            <div className="state-box">Running PyTorch temporal model inference...</div>
          ) : (
            <>
              {data.sufficient_history === false && (
                <div className="notice">
                  <div>
                    <strong>Partial Context:</strong> Only {data.history_available_minutes} / {data.history_length_required} real prior minutes exist before this window; earliest steps are padded for display only.
                  </div>
                </div>
              )}

              <div className="grid-4">
                <div className="card">
                  <div className="kpi-label">Model &amp; Context</div>
                  <div className="kpi-value" style={{ fontSize: 20, color: 'var(--accent-blue)' }}>
                    {data.model_arch.toUpperCase()}
                  </div>
                  <div className="kpi-foot">T = {data.temperature} · {data.history_available_minutes ?? 15}/{data.history_length_required ?? 15}m history</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Next-5m Risk Estimate</div>
                  <div className="kpi-value">{fmtPct(data.summary.any_attack_nextK_probability)}</div>
                  <div className="kpi-foot">
                    <span className={riskBadgeClass(data.summary.overall_risk_level)}>{data.summary.overall_risk_level}</span>
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">Current Window Stage</div>
                  <div className="kpi-value" style={{ fontSize: 19 }}>{data.current_state.active_stage}</div>
                  <div className="kpi-foot">{data.current_state.dominant_label} · {shortTs(data.timestamp)}</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Peak Horizon Prob</div>
                  <div className="kpi-value" style={{ color: data.summary.peak_future_probability >= 0.5 ? 'var(--status-crit)' : 'var(--status-ok)' }}>
                    {fmtPct(data.summary.peak_future_probability)}
                  </div>
                  <div className="kpi-foot">Calibrated probability</div>
                </div>
              </div>

              <div className="card">
                <div className="card-header">
                  <div>
                    <div className="card-title">Historical Trend (L=15m) &amp; Future Risk Visualization (K=5m)</div>
                    <div className="card-sub">Ground-truth future ratios are shown only for offline replay verification</div>
                  </div>
                </div>
                <div style={{ width: '100%', height: 280 }}>
                  <ResponsiveContainer>
                    <ComposedChart data={combinedChart}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" tick={{ fill: '#64748b', fontSize: 10 }} minTickGap={18} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                      <Tooltip />
                      <ReferenceLine x={shortTs(data.timestamp)} stroke="#64748b" strokeDasharray="4 4" label={{ value: 'NOW', fill: '#475569', fontSize: 10 }} />
                      <Bar dataKey="actual_ratio" name="Actual Attack Ratio" fill="#cbd5e1" />
                      <Line type="monotone" dataKey="forecast_prob" name="Forecast Risk Prob" stroke="#2563eb" strokeWidth={2.4} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="forecast_intensity" name="Forecast Intensity" stroke="#475569" strokeWidth={1.8} strokeDasharray="4 3" dot={{ r: 3 }} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-header"><div className="card-title">Step-by-Step Horizon Forecast</div></div>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Step</th>
                          <th>Risk Prob</th>
                          <th>Level</th>
                          <th>Intensity</th>
                          <th>Pred Stage</th>
                          <th>Replay Actual</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.forecast_steps.map((s: any) => (
                          <tr key={s.step}>
                            <td className="mono">{s.step}</td>
                            <td className="mono">{fmtPct(s.attack_probability)}</td>
                            <td><span className={riskBadgeClass(s.risk_level)}>{s.risk_level}</span></td>
                            <td className="mono">{fmtPct(s.forecast_intensity)}</td>
                            <td>{s.predicted_stage}</td>
                            <td className="mono" style={{ fontSize: 11.5 }}>
                              {s.actual_attack === null ? '—' : `${s.actual_attack ? 'ATK' : 'BEN'} (${s.actual_stage})`}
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
                      <div className="card-sub">Historical minutes contributing most to this forecast</div>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <BarChart data={data.temporal_attention}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="offset_min" tickFormatter={(v) => `${v}m`} tick={{ fill: '#64748b', fontSize: 10 }} />
                        <YAxis tick={{ fill: '#64748b', fontSize: 10 }} />
                        <Tooltip />
                        <Bar dataKey="weight" name="Attention Weight" fill="#2563eb" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="notice notice-info">
                <div>{data.caveat}</div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
};
