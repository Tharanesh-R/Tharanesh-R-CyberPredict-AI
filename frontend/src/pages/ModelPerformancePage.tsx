import React, { useCallback, useEffect, useState } from 'react';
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
import { api } from '../services/api';
import { fmtPct } from '../services/formatters';
import type { ModelMetricsResponse } from '../types/api';
import { ChartTooltip } from '../components/ChartTooltip';
import { ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<ModelMetricsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [evalProto, setEvalProto] = useState<'cross_day' | 'within_block'>('cross_day');

  const load = useCallback(() => {
    setLoading(true);
    setErr(null);
    api
      .modelMetrics()
      .then(setData)
      .catch((e) => setErr(e?.message || 'Unable to load model benchmarks'))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <LoadingState message="Loading model evaluation benchmarks..." />;
  if (err) return <ErrorState title="Model metrics unavailable" message={err} onRetry={load} />;
  if (!data) return null;

  const det = data.detection_baselines;
  const fc = data.forecast_baselines;
  const tm = data.temporal_models;
  const cal = data.calibration;

  const fcCompare: any[] = [];
  const baseKey = evalProto === 'cross_day' ? 'protocol_f1_cross_day' : 'protocol_f2_within_block';
  if (fc?.[baseKey]?.models) {
    Object.entries(fc[baseKey].models).forEach(([name, m]: any) => {
      fcCompare.push({
        model: name.replace('Persistence_y_t', 'Persist (y_t)'),
        f1: m.avg_f1,
        pr_auc: m.avg_pr_auc,
        brier: m.avg_brier,
      });
    });
  }
  if (tm?.[evalProto]?.models) {
    Object.entries(tm[evalProto].models).forEach(([arch, r]: any) => {
      const c = r.test_calibrated;
      fcCompare.push({
        model: `${arch.toUpperCase()} (PT)`,
        f1: c.avg_f1,
        pr_auc: c.avg_pr_auc,
        brier: c.avg_brier,
      });
    });
  }

  const selArch =
    evalProto === 'cross_day' ? tm?.selected_cross_day_model : tm?.selected_within_block_model;
  const horizonRows =
    selArch && tm?.[evalProto]?.models?.[selArch]?.test_calibrated?.horizons
      ? Object.entries(tm[evalProto].models[selArch].test_calibrated.horizons).map(([k, h]: any) => ({
          horizon: k,
          f1: h.f1,
          pr_auc: h.pr_auc,
          brier: h.brier_score,
        }))
      : [];

  const calKey = evalProto === 'cross_day' ? 'cross_day_calibration' : 'within_block_calibration';
  const relCal =
    selArch && cal?.[calKey]?.[selArch]?.reliability_cal
      ? cal[calKey][selArch].reliability_cal
      : [];

  const detRows = Object.entries(det?.cicids2017?.static_binary?.models || {}).map(([name, d]: any) => ({
    name,
    ...d.test,
    unseen_f1: det?.cicids2017?.chronological_unseen_day_binary?.models?.[name]?.test?.f1,
    unseen_pr_auc: det?.cicids2017?.chronological_unseen_day_binary?.models?.[name]?.test?.pr_auc,
  }));

  return (
    <div className="stack-16">
      <NoticeBanner variant="info">
        <strong>Strict Metric Separation:</strong> Static flow <em>detection</em> metrics are never
        mixed with <em>temporal forecasting</em> metrics. All forecasting numbers use chronological
        splits with zero random shuffling.
      </NoticeBanner>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              1. Temporal Forecasting Comparison —{' '}
              {evalProto === 'cross_day'
                ? 'Cross-Day (Train Mon–Wed → Test Friday)'
                : 'Within-Block (Stage-Aware Chronological)'}
            </div>
            <div className="card-sub">
              Lagged baselines vs PyTorch Temporal World Models (L=15m → K=5m, calibrated)
            </div>
          </div>
          <div className="controls-row">
            <select
              className="select"
              value={evalProto}
              onChange={(e) => setEvalProto(e.target.value as 'cross_day' | 'within_block')}
              aria-label="Evaluation protocol"
            >
              <option value="cross_day">Protocol F1: Cross-Day</option>
              <option value="within_block">Protocol F2: Within-Block</option>
            </select>
            {selArch && <span className="badge badge-violet">Selected: {selArch.toUpperCase()}</span>}
          </div>
        </div>
        <div style={{ width: '100%', height: 275 }}>
          <ResponsiveContainer>
            <BarChart data={fcCompare} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
              <XAxis dataKey="model" tick={{ fill: '#b4c0d3', fontSize: 10.5 }} />
              <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
              <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(4)} />} />
              <Legend />
              <Bar dataKey="pr_auc" name="Avg PR-AUC" fill="#38bdf8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="f1" name="Avg F1" fill="#818cf8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="brier" name="Avg Brier (lower better)" fill="#f59e0b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              Multi-Step Horizon Curve ({selArch?.toUpperCase() || '—'})
            </div>
          </div>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={horizonRows} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                <XAxis dataKey="horizon" tick={{ fill: '#b4c0d3', fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(4)} />} />
                <Legend />
                <Line type="monotone" dataKey="pr_auc" name="PR-AUC" stroke="#38bdf8" strokeWidth={2} isAnimationActive={false} />
                <Line type="monotone" dataKey="f1" name="F1" stroke="#818cf8" strokeWidth={2} isAnimationActive={false} />
                <Line type="monotone" dataKey="brier" name="Brier" stroke="#f59e0b" strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                Reliability Diagram (t+1, Calibrated)
              </div>
              <div className="card-sub">
                Temperature T = {selArch ? cal?.[calKey]?.[selArch]?.temperature ?? '—' : '—'} (validation-only fit)
              </div>
            </div>
          </div>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={relCal} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                <XAxis
                  dataKey="mean_predicted_prob"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: '#7c8ba4', fontSize: 10 }}
                />
                <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(3)} />} />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="observed_frequency"
                  name="Observed Freq"
                  stroke="#10b981"
                  strokeWidth={2.2}
                  dot={{ r: 4 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="mean_predicted_prob"
                  name="Ideal Diagonal"
                  stroke="#64748b"
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">
            2. Flow-Level Detection Baselines (CIC-IDS2017 Static vs Unseen-Day Holdout)
          </div>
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
                  <td className="text-right mono" style={{ color: 'var(--accent-blue)' }}>
                    {r.unseen_f1 !== undefined ? fmtPct(r.unseen_f1) : '—'}
                  </td>
                  <td className="text-right mono">
                    {r.unseen_pr_auc !== undefined ? r.unseen_pr_auc?.toFixed(4) : '—'}
                  </td>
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
              <div className="card-title">
                3. Cross-Dataset Domain Shift (CIC-IDS2017 ↔ ToN-IoT Static Zero-Shot Transfer)
              </div>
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
