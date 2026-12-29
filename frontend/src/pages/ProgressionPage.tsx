import React, { useCallback, useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { api } from '../services/api';
import { fmtPct, shortTs } from '../services/formatters';
import type { DemoEvent, ForecastResponse } from '../types/api';
import { RiskBadge } from '../components/StatusBadge';
import { ChartTooltip } from '../components/ChartTooltip';
import { ErrorState, LoadingState } from '../components/StateViews';

export const ProgressionPage: React.FC = () => {
  const [events, setEvents] = useState<DemoEvent[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number | undefined>(undefined);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .demoEvents()
      .then((res) => {
        const evs = res.events || [];
        setEvents(evs);
        const ps = evs.find((e) => e.dominant_label === 'PortScan');
        const nextIdx = ps ? ps.window_index : evs[0]?.window_index;
        setSelectedIdx(nextIdx);
      })
      .catch((e) => {
        setErr(e?.message || 'Unable to load replay events');
        setLoading(false);
      });
  }, []);

  const loadProgression = useCallback(() => {
    if (selectedIdx === undefined) return;
    setLoading(true);
    setErr(null);
    api
      .forecast({ window_index: selectedIdx, protocol: 'within_block' })
      .then(setForecast)
      .catch((e) => setErr(e?.message || 'Progression inference failed'))
      .finally(() => setLoading(false));
  }, [selectedIdx]);

  useEffect(() => {
    loadProgression();
  }, [loadProgression]);

  const stageChart = (forecast?.forecast_steps || []).map((s) => ({
    step: s.step,
    ...s.stage_probabilities,
  }));

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <div className="card-title">Attack Progression Timeline Estimator</div>
            <div className="card-sub">
              Multi-step stage transition probabilities (Protocol F2: within-block stage-aware temporal world model)
            </div>
          </div>
        </div>
        <div className="controls-row">
          {events.map((ev) => (
            <button
              key={ev.window_index}
              className={`btn btn-sm ${selectedIdx === ev.window_index ? 'btn-primary' : ''}`}
              onClick={() => setSelectedIdx(ev.window_index)}
            >
              {ev.title}
            </button>
          ))}
        </div>
      </div>

      {err ? (
        <ErrorState title="Progression forecast unavailable" message={err} onRetry={loadProgression} />
      ) : loading || !forecast ? (
        <LoadingState message="Loading attack progression timeline..." />
      ) : (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">
                  Estimated Stage Progression Chain ({shortTs(forecast.timestamp)})
                </div>
                <div className="card-sub">
                  Model: {forecast.model_arch.toUpperCase()} · Session: {forecast.session_name}
                </div>
              </div>
              <RiskBadge level={forecast.summary.overall_risk_level} />
            </div>
            <div className="chain-row" style={{ padding: '6px 0' }}>
              <span className="chain-node active">NOW: {forecast.current_state.active_stage}</span>
              {forecast.forecast_steps.map((s) => (
                <React.Fragment key={s.step}>
                  <span className="chain-arrow">→</span>
                  <div
                    className="chain-node"
                    style={{
                      borderColor:
                        s.predicted_stage !== 'Benign'
                          ? 'var(--status-crit-border)'
                          : 'var(--status-ok-border)',
                    }}
                  >
                    <div className="mono text-muted" style={{ fontSize: 10 }}>
                      {s.step} · {fmtPct(s.attack_probability)}
                    </div>
                    <div>{s.predicted_stage}</div>
                  </div>
                </React.Fragment>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">
                Predicted Stage Probability Distribution Across Next 5 Minutes
              </div>
            </div>
            <div style={{ width: '100%', height: 295 }}>
              <ResponsiveContainer>
                <BarChart data={stageChart} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                  <XAxis dataKey="step" tick={{ fill: '#b4c0d3', fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                  <Tooltip content={<ChartTooltip formatter={(v) => fmtPct(Number(v))} />} />
                  <Legend />
                  <Bar dataKey="Benign" stackId="a" fill="#10b981" isAnimationActive={false} />
                  <Bar dataKey="Reconnaissance" stackId="a" fill="#f59e0b" isAnimationActive={false} />
                  <Bar dataKey="BruteForce" stackId="a" fill="#f97316" isAnimationActive={false} />
                  <Bar dataKey="DoS_DDoS" stackId="a" fill="#ef4444" isAnimationActive={false} />
                  <Bar dataKey="WebAttack" stackId="a" fill="#818cf8" isAnimationActive={false} />
                  <Bar dataKey="Bot_Infiltration" stackId="a" fill="#38bdf8" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">MITRE ATT&amp;CK Forecast Evidence</div>
            </div>
            {forecast.mitre_forecast_mapping?.assigned ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Technique</th>
                      <th>Tactic</th>
                      <th>Confidence</th>
                      <th>Observed Indicators</th>
                      <th>Limitations</th>
                    </tr>
                  </thead>
                  <tbody>
                    {forecast.mitre_forecast_mapping.techniques.map((t) => (
                      <tr key={t.technique_id}>
                        <td>
                          <span className="badge badge-violet">{t.technique_id}</span>
                          <div style={{ fontSize: 11.5, marginTop: 3 }}>{t.technique_name}</div>
                        </td>
                        <td>{t.tactic}</td>
                        <td className="mono">
                          {t.confidence_level} ({fmtPct(t.confidence_score)})
                        </td>
                        <td style={{ fontSize: 11.5 }}>
                          {(t.observed_indicators || []).join('; ')}
                        </td>
                        <td className="text-secondary" style={{ fontSize: 11.5 }}>
                          {t.limitations}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="field-hint">{forecast.mitre_forecast_mapping?.reason}</div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
