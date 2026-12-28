import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { api, fmtPct, riskBadgeClass, shortTs } from '../services/api';

export const ProgressionPage: React.FC = () => {
  const [events, setEvents] = useState<any[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number | undefined>(undefined);
  const [forecast, setForecast] = useState<any>(null);

  useEffect(() => {
    api.demoEvents().then((res) => {
      const evs = res.events || [];
      setEvents(evs);
      const ps = evs.find((e: any) => e.dominant_label === 'PortScan');
      setSelectedIdx(ps ? ps.window_index : evs[0]?.window_index);
    });
  }, []);

  useEffect(() => {
    if (selectedIdx === undefined) return;
    api.forecast({ window_index: selectedIdx, protocol: 'within_block' }).then(setForecast);
  }, [selectedIdx]);

  const stageChart = (forecast?.forecast_steps || []).map((s: any) => ({
    step: s.step,
    ...s.stage_probabilities,
  }));

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <div className="card-title">Attack Progression Timeline Estimator</div>
            <div className="card-sub">Multi-step stage transition probabilities (Protocol F2: within-block stage-aware temporal world model)</div>
          </div>
        </div>
        <div className="controls-row">
          {events.map((ev) => (
            <button
              key={ev.window_index}
              className={`btn ${selectedIdx === ev.window_index ? 'btn-primary' : ''}`}
              onClick={() => setSelectedIdx(ev.window_index)}
            >
              {ev.title}
            </button>
          ))}
        </div>
      </div>

      {!forecast ? (
        <div className="state-box">Loading progression timeline...</div>
      ) : (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Estimated Stage Progression Chain ({shortTs(forecast.timestamp)})</div>
                <div className="card-sub">Model: {forecast.model_arch.toUpperCase()} · Session: {forecast.session_name}</div>
              </div>
              <span className={riskBadgeClass(forecast.summary.overall_risk_level)}>
                {forecast.summary.overall_risk_level}
              </span>
            </div>
            <div className="chain-row" style={{ padding: '8px 0' }}>
              <span className="chain-node active">NOW: {forecast.current_state.active_stage}</span>
              {forecast.forecast_steps.map((s: any) => (
                <React.Fragment key={s.step}>
                  <span className="chain-arrow">→</span>
                  <div className="chain-node" style={{ borderColor: s.predicted_stage !== 'Benign' ? '#ef4444' : '#10b981' }}>
                    <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>{s.step} · {fmtPct(s.attack_probability)}</div>
                    <div>{s.predicted_stage}</div>
                  </div>
                </React.Fragment>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">Predicted Stage Probability Distribution Across Next 5 Minutes</div>
            </div>
            <div style={{ width: '100%', height: 290 }}>
              <ResponsiveContainer>
                <BarChart data={stageChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="step" tick={{ fill: '#334155', fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="Benign" stackId="a" fill="#059669" />
                  <Bar dataKey="Reconnaissance" stackId="a" fill="#d97706" />
                  <Bar dataKey="BruteForce" stackId="a" fill="#ea580c" />
                  <Bar dataKey="DoS_DDoS" stackId="a" fill="#dc2626" />
                  <Bar dataKey="WebAttack" stackId="a" fill="#475569" />
                  <Bar dataKey="Bot_Infiltration" stackId="a" fill="#2563eb" />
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
                      <th>Technique ID</th>
                      <th>Technique</th>
                      <th>Tactic</th>
                      <th>Confidence</th>
                      <th>Observed Indicators</th>
                      <th>Limitations</th>
                    </tr>
                  </thead>
                  <tbody>
                    {forecast.mitre_forecast_mapping.techniques.map((t: any) => (
                      <tr key={t.technique_id}>
                        <td><span className="badge badge-violet">{t.technique_id}</span></td>
                        <td>{t.technique_name}</td>
                        <td>{t.tactic}</td>
                        <td className="mono">{t.confidence_level} ({fmtPct(t.confidence_score)})</td>
                        <td style={{ fontSize: 11.5 }}>{(t.observed_indicators || []).join('; ')}</td>
                        <td style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{t.limitations}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="kpi-foot">{forecast.mitre_forecast_mapping?.reason}</div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
