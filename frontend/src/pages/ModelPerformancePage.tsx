import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { api, fmtPct } from '../services/api';

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    api.modelMetrics().then(setData);
  }, []);

  if (!data) return <div className="state-box">Loading model evaluation benchmarks...</div>;

  const det = data.detection_baselines;
  const fc = data.forecast_baselines;
  const tm = data.temporal_models;
  const cal = data.calibration;

  // Cross-day forecasting comparison: Phase 3 baselines vs Phase 4 PyTorch world models
  const fcCompare: any[] = [];
  if (fc?.protocol_f1_cross_day?.models) {
    Object.entries(fc.protocol_f1_cross_day.models).forEach(([name, m]: any) => {
      fcCompare.push({
        model: name.replace('Persistence_y_t', 'Persist (y_t)'),
        group: 'Baseline',
        f1: m.avg_f1,
        pr_auc: m.avg_pr_auc,
        brier: m.avg_brier,
        mae: m.avg_intensity_mae,
      });
    });
  }
  if (tm?.cross_day?.models) {
    Object.entries(tm.cross_day.models).forEach(([arch, r]: any) => {
      const c = r.test_calibrated;
      fcCompare.push({
        model: `${arch.toUpperCase()} (PT)`,
        group: 'Temporal',
        f1: c.avg_f1,
        pr_auc: c.avg_pr_auc,
        brier: c.avg_brier,
        mae: c.avg_intensity_mae,
      });
    });
  }

  // Horizon curve for selected cross-day PyTorch model
  const selArch = tm?.selected_cross_day_model;
  const horizonRows = selArch
    ? Object.entries(tm.cross_day.models[selArch].test_calibrated.horizons).map(([k, h]: any) => ({
        horizon: k,
        f1: h.f1,
        pr_auc: h.pr_auc,
        roc_auc: h.roc_auc,
        brier: h.brier_score,
      }))
    : [];

  // Reliability diagram for selected cross-day model
  const relCal = selArch && cal?.cross_day_calibration?.[selArch]?.reliability_cal
    ? cal.cross_day_calibration[selArch].reliability_cal
    : [];

  // Detection table rows
  const detRows = Object.entries(det?.cicids2017?.static_binary?.models || {}).map(([name, d]: any) => ({
    name,
    ...d.test,
    unseen_f1: det?.cicids2017?.chronological_unseen_day_binary?.models?.[name]?.test?.f1,
    unseen_pr_auc: det?.cicids2017?.chronological_unseen_day_binary?.models?.[name]?.test?.pr_auc,
  }));

  return (
    <div className="stack-16">
      <div className="notice notice-info">
        <div>
          <strong>Strict Metric Separation:</strong> Static flow <em>detection</em> metrics (top) are never mixed with{' '}
          <em>temporal forecasting</em> metrics (middle &amp; bottom). All forecasting numbers use chronological splits with zero shuffling.
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">1. Temporal Forecasting Comparison — Protocol F1: Cross-Day (Train Mon–Wed → Test Friday)</div>
            <div className="card-sub">Baselines (lagged features) vs PyTorch Temporal World Models (L=15m → K=5m, calibrated)</div>
          </div>
          {selArch && <span className="badge badge-violet">Selected: {selArch.toUpperCase()}</span>}
        </div>
        <div style={{ width: '100%', height: 270 }}>
          <ResponsiveContainer>
            <BarChart data={fcCompare}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="model" tick={{ fill: '#334155', fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="pr_auc" name="Avg PR-AUC" fill="#2563eb" radius={[3, 3, 0, 0]} />
              <Bar dataKey="f1" name="Avg F1" fill="#475569" radius={[3, 3, 0, 0]} />
              <Bar dataKey="brier" name="Avg Brier (lower better)" fill="#d97706" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Multi-Step Forecasting Performance ({selArch?.toUpperCase() || '—'})</div>
          </div>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={horizonRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="horizon" tick={{ fill: '#334155', fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="pr_auc" name="PR-AUC" stroke="#2563eb" strokeWidth={2} />
                <Line type="monotone" dataKey="f1" name="F1" stroke="#475569" strokeWidth={2} />
                <Line type="monotone" dataKey="brier" name="Brier" stroke="#d97706" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Forecast Calibration — Reliability Diagram (t+1, Calibrated)</div>
              <div className="card-sub">
                Temperature T = {selArch ? cal?.cross_day_calibration?.[selArch]?.temperature : '—'} (fit strictly on validation Thursday)
              </div>
            </div>
          </div>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={relCal}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="mean_predicted_prob" type="number" domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="observed_frequency" name="Observed Freq" stroke="#059669" strokeWidth={2.2} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="mean_predicted_prob" name="Ideal Diagonal" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">2. Flow-Level Detection Baselines (CIC-IDS2017 Static vs Unseen-Day Holdout)</div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="text-right">Static Acc</th>
                <th className="text-right">Precision</th>
                <th className="text-right">Recall</th>
                <th className="text-right">Static F1</th>
                <th className="text-right">PR-AUC</th>
                <th className="text-right">Unseen-Day F1 (Fri PM)</th>
                <th className="text-right">Unseen-Day PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {detRows.map((r: any) => (
                <tr key={r.name}>
                  <td style={{ fontWeight: 600 }}>{r.name}</td>
                  <td className="text-right mono">{fmtPct(r.accuracy)}</td>
                  <td className="text-right mono">{fmtPct(r.precision)}</td>
                  <td className="text-right mono">{fmtPct(r.recall)}</td>
                  <td className="text-right mono">{fmtPct(r.f1)}</td>
                  <td className="text-right mono">{r.pr_auc?.toFixed(4)}</td>
                  <td className="text-right mono" style={{ color: 'var(--accent-cyan)' }}>{r.unseen_f1 !== undefined ? fmtPct(r.unseen_f1) : '—'}</td>
                  <td className="text-right mono">{r.unseen_pr_auc !== undefined ? r.unseen_pr_auc?.toFixed(4) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {det?.cross_dataset_transfer && (
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">3. Cross-Dataset Domain Shift (CIC-IDS2017 ↔ ToN-IoT Static Zero-Shot Transfer)</div>
              <div className="card-sub">{det.cross_dataset_transfer.interpretation}</div>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Transfer Direction</th>
                  <th className="text-right">Accuracy</th>
                  <th className="text-right">Precision</th>
                  <th className="text-right">Recall</th>
                  <th className="text-right">F1</th>
                  <th className="text-right">ROC-AUC</th>
                  <th className="text-right">PR-AUC</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>CIC-IDS2017 → ToN-IoT</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.cicids_to_ton_iot.accuracy)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.cicids_to_ton_iot.precision)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.cicids_to_ton_iot.recall)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.cicids_to_ton_iot.f1)}</td>
                  <td className="text-right mono">{det.cross_dataset_transfer.cicids_to_ton_iot.roc_auc?.toFixed(4)}</td>
                  <td className="text-right mono">{det.cross_dataset_transfer.cicids_to_ton_iot.pr_auc?.toFixed(4)}</td>
                </tr>
                <tr>
                  <td>ToN-IoT → CIC-IDS2017</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.ton_iot_to_cicids.accuracy)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.ton_iot_to_cicids.precision)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.ton_iot_to_cicids.recall)}</td>
                  <td className="text-right mono">{fmtPct(det.cross_dataset_transfer.ton_iot_to_cicids.f1)}</td>
                  <td className="text-right mono">{det.cross_dataset_transfer.ton_iot_to_cicids.roc_auc?.toFixed(4)}</td>
                  <td className="text-right mono">{det.cross_dataset_transfer.ton_iot_to_cicids.pr_auc?.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
