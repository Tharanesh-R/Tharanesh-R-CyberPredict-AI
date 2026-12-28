import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';
import { api, fmtPct } from '../services/api';

export const ExplainabilityPage: React.FC = () => {
  const [xai, setXai] = useState<any>(null);
  const [fc, setFc] = useState<any>(null);
  const [selectedEx, setSelectedEx] = useState<number>(0);

  useEffect(() => {
    api.explainability().then(setXai);
    api.forecast({ protocol: 'cross_day' }).then(setFc);
  }, []);

  if (!xai) return <div className="state-box">Loading real SHAP explanations...</div>;

  const ex = xai.local_flow_examples?.[selectedEx];

  return (
    <div className="stack-16">
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Global Flow Detection Drivers (Mean |SHAP|)</div>
              <div className="card-sub">{xai.detection_shap_method} · Model: {xai.detection_model} (n={xai.n_detection_samples_explained})</div>
            </div>
          </div>
          <div style={{ width: '100%', height: 300 }}>
            <ResponsiveContainer>
              <BarChart data={(xai.global_detection_shap || []).slice(0, 12)} layout="vertical" margin={{ left: 20, right: 14 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fill: '#64748b', fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" width={155} tick={{ fill: '#334155', fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#2563eb" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Global Next-Minute Forecast Drivers (Mean |SHAP|)</div>
              <div className="card-sub">{xai.forecast_shap_method}</div>
            </div>
          </div>
          <div style={{ width: '100%', height: 300 }}>
            <ResponsiveContainer>
              <BarChart data={(xai.global_forecast_shap_t1 || []).slice(0, 12)} layout="vertical" margin={{ left: 20, right: 14 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fill: '#64748b', fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" width={165} tick={{ fill: '#334155', fontSize: 10.5 }} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#475569" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Local Per-Flow SHAP Attribution</div>
            <div className="card-sub">Inspect exactly why individual real traffic flows increased or decreased predicted attack risk</div>
          </div>
          <select className="select" value={selectedEx} onChange={(e) => setSelectedEx(Number(e.target.value))}>
            {(xai.local_flow_examples || []).map((item: any, i: number) => (
              <option key={i} value={i}>
                {item.true_label} ({fmtPct(item.predicted_attack_prob)})
              </option>
            ))}
          </select>
        </div>
        {ex && (
          <div className="grid-2-asym">
            <div style={{ width: '100%', height: 260 }}>
              <ResponsiveContainer>
                <BarChart data={ex.top_contributions} layout="vertical" margin={{ left: 24, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fill: '#64748b', fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={150} tick={{ fill: '#334155', fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="shap_value" name="SHAP Contribution">
                    {ex.top_contributions.map((c: any, idx: number) => (
                      <Cell key={idx} fill={c.shap_value >= 0 ? '#dc2626' : '#059669'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="stack-16">
              <div>
                <div className="kpi-label">Example Flow Summary</div>
                <div style={{ marginTop: 6, fontSize: 13 }}>
                  True Label: <strong className="mono">{ex.true_label}</strong><br />
                  Stage: <strong>{ex.stage}</strong><br />
                  Predicted Prob: <strong className="mono">{fmtPct(ex.predicted_attack_prob)}</strong> (Base: {ex.base_value})
                </div>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                <span style={{ color: '#ef4444' }}>■ Red bars</span> push the prediction toward <strong>ATTACK</strong>.<br />
                <span style={{ color: '#10b981' }}>■ Green bars</span> push the prediction toward <strong>BENIGN</strong>.
              </div>
            </div>
          </div>
        )}
      </div>

      {fc && (
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">PyTorch Temporal World Model — Gradient Saliency ({fc.model_arch.toUpperCase()})</div>
              <div className="card-sub">Input-gradient × value attribution across the 15-minute lookback window at {fc.timestamp}</div>
            </div>
          </div>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={fc.feature_saliency}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="feature" tick={{ fill: '#334155', fontSize: 10 }} interval={0} angle={-18} textAnchor="end" height={60} />
                <YAxis tick={{ fill: '#64748b', fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="contribution" name="Relative Saliency" fill="#2563eb" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
};
