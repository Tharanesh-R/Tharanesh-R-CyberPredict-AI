import React, { useCallback, useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { BrainCircuit, Play } from 'lucide-react';
import { api } from '../services/api';
import { fmtPct } from '../services/formatters';
import type {
  DetectionSample,
  ExplainabilityResponse,
  ExplainFlowResponse,
  ForecastResponse,
} from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { AiPredictionBadge } from '../components/StatusBadge';
import { ChartTooltip } from '../components/ChartTooltip';
import { ShapDivergingChart } from '../components/ShapDivergingChart';
import { EmptyState, ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';

export const ExplainabilityPage: React.FC = () => {
  const [xai, setXai] = useState<ExplainabilityResponse | null>(null);
  const [fc, setFc] = useState<ForecastResponse | null>(null);
  const [samples, setSamples] = useState<DetectionSample[]>([]);
  const [selectedEx, setSelectedEx] = useState<number>(0);

  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [fcErr, setFcErr] = useState<string | null>(null);

  // Live single-flow SHAP runner state (POST /api/explainability/flow)
  const [sampleIdx, setSampleIdx] = useState<string>('');
  const [liveShap, setLiveShap] = useState<ExplainFlowResponse | null>(null);
  const [liveBusy, setLiveBusy] = useState<boolean>(false);
  const [liveErr, setLiveErr] = useState<string | null>(null);

  const loadAll = useCallback(() => {
    setLoading(true);
    setErr(null);
    setFcErr(null);

    api
      .explainability()
      .then((res) => setXai(res))
      .catch((e) => setErr(e?.message || 'Explainability artifacts unavailable'))
      .finally(() => setLoading(false));

    api
      .forecast({ protocol: 'cross_day' })
      .then(setFc)
      .catch((e) => setFcErr(e?.message || 'Temporal saliency unavailable'));

    api
      .detectionSamples(undefined, 25)
      .then((res) => {
        const list = res.samples || [];
        setSamples(list);
        if (list.length > 0) setSampleIdx(String(list[0].sample_index));
      })
      .catch(() => null);
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const runLiveShap = async () => {
    if (!sampleIdx) return;
    setLiveBusy(true);
    setLiveErr(null);
    try {
      const res = await api.explainFlow(Number(sampleIdx));
      setLiveShap(res);
    } catch (e: any) {
      setLiveErr(e?.message || 'Failed to compute live SHAP attribution');
    } finally {
      setLiveBusy(false);
    }
  };

  if (loading) return <LoadingState message="Loading real SHAP TreeExplainer attributions..." />;
  if (err) return <ErrorState title="SHAP explainability unavailable" message={err} onRetry={loadAll} />;
  if (!xai) return <EmptyState title="No explainability artifacts found" />;

  const ex = xai.local_flow_examples?.[selectedEx];

  return (
    <div className="stack-16">
      <NoticeBanner variant="info">
        <strong>Real Model Attributions Only:</strong> Every chart below renders verified{' '}
        <span className="mono">SHAP TreeExplainer</span> values computed from the trained{' '}
        <span className="mono">{xai.detection_model}</span> detector and PyTorch temporal gradients.
        Red bars increase predicted attack risk; green bars push the prediction toward benign.
      </NoticeBanner>

      {/* Summary KPIs */}
      <div className="grid-4">
        <KpiCard
          label="Detection Model"
          value={xai.detection_model}
          valueSize={17}
          valueColor="var(--accent-blue)"
          foot={xai.detection_shap_method}
          tone="blue"
        />
        <KpiCard
          label="Flows Explained"
          value={xai.n_detection_samples_explained}
          foot="Balanced benign/attack sample"
        />
        <KpiCard
          label="Top Global Driver"
          value={xai.global_detection_shap?.[0]?.feature || '—'}
          valueSize={14}
          foot={
            xai.global_detection_shap?.[0]
              ? `Mean |SHAP| ${xai.global_detection_shap[0].mean_abs_shap.toFixed(4)} (${(xai.global_detection_shap[0].relative_importance * 100).toFixed(1)}%)`
              : undefined
          }
          tone="warn"
        />
        <KpiCard
          label="Forecast Explainer"
          value={xai.global_forecast_shap_t1?.length ? 'XGBoost t+1' : 'Unavailable'}
          valueSize={17}
          foot={xai.forecast_shap_method}
        />
      </div>

      {/* Global SHAP Charts */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Global Flow Detection Drivers (Mean |SHAP|)</div>
              <div className="card-sub">
                Top 12 features driving {xai.detection_model} classifications
              </div>
            </div>
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer>
              <BarChart
                data={(xai.global_detection_shap || []).slice(0, 12)}
                layout="vertical"
                margin={{ left: 10, right: 16, top: 4, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" horizontal={false} />
                <XAxis type="number" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" width={160} tick={{ fill: '#b4c0d3', fontSize: 10.5 }} />
                <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(5)} />} />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#38bdf8" radius={[0, 4, 4, 0]} isAnimationActive={false} />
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
          {(xai.global_forecast_shap_t1 || []).length === 0 ? (
            <EmptyState title="Forecast SHAP artifacts unavailable" />
          ) : (
            <div style={{ width: '100%', height: 320 }}>
              <ResponsiveContainer>
                <BarChart
                  data={(xai.global_forecast_shap_t1 || []).slice(0, 12)}
                  layout="vertical"
                  margin={{ left: 10, right: 16, top: 4, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" horizontal={false} />
                  <XAxis type="number" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={168} tick={{ fill: '#b4c0d3', fontSize: 10 }} />
                  <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(5)} />} />
                  <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#818cf8" radius={[0, 4, 4, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Live Single-Flow On-Demand SHAP Runner (POST /api/explainability/flow) */}
      <div className="card card-accent">
        <div className="card-header">
          <div>
            <div className="card-title">
              <BrainCircuit size={15} style={{ color: 'var(--accent-blue)' }} />
              On-Demand Single-Flow SHAP Attribution
              <span className="badge badge-cyan">LIVE API</span>
            </div>
            <div className="card-sub">
              Execute <span className="mono">POST /api/explainability/flow</span> against any real CIC-IDS2017 flow sample
            </div>
          </div>
          <div className="controls-row">
            <select
              className="select"
              value={sampleIdx}
              onChange={(e) => setSampleIdx(e.target.value)}
              disabled={samples.length === 0}
              aria-label="Choose CIC-IDS2017 sample flow"
            >
              {samples.length === 0 && <option value="">No sample flows loaded</option>}
              {samples.map((s) => (
                <option key={s.sample_index} value={s.sample_index}>
                  #{s.sample_index} · {s.true_label} ({fmtPct(s.attack_probability)})
                </option>
              ))}
            </select>
            <button
              className="btn btn-primary"
              disabled={liveBusy || !sampleIdx}
              onClick={runLiveShap}
            >
              <Play size={12} /> {liveBusy ? 'Computing...' : 'Explain Flow'}
            </button>
          </div>
        </div>

        {liveErr && <NoticeBanner variant="error">{liveErr}</NoticeBanner>}

        {liveShap && (
          <div className="stack-12" style={{ marginTop: 8 }}>
            <div className="grid-4" style={{ gap: 10 }}>
              <div className="kv-item">
                <div className="kv-label">Model</div>
                <div className="kv-val mono" style={{ fontSize: 12.5 }}>{liveShap.model_name}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Prediction</div>
                <div style={{ marginTop: 4 }}>
                  <AiPredictionBadge prediction={liveShap.predicted_label} />
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Base → Predicted Prob</div>
                <div className="kv-val mono" style={{ fontSize: 13 }}>
                  {liveShap.base_value.toFixed(3)} → {fmtPct(liveShap.predicted_attack_prob)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Ground Truth</div>
                <div className="kv-val mono" style={{ fontSize: 12.5 }}>
                  {liveShap.true_label || '—'}
                </div>
              </div>
            </div>
            <ShapDivergingChart contributions={liveShap.top_contributions} height={280} showTable={true} />
          </div>
        )}
      </div>

      {/* Cached Local Per-Flow Examples */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Cached Local Per-Flow SHAP Examples</div>
            <div className="card-sub">
              Diverging attribution showing which flow features pushed predictions toward ATTACK vs BENIGN
            </div>
          </div>
          <select
            className="select"
            value={selectedEx}
            onChange={(e) => setSelectedEx(Number(e.target.value))}
            aria-label="Select cached SHAP example"
          >
            {(xai.local_flow_examples || []).map((item, i) => (
              <option key={i} value={i}>
                {item.true_label} ({fmtPct(item.predicted_attack_prob)})
              </option>
            ))}
          </select>
        </div>

        {ex ? (
          <div className="stack-12">
            <div className="grid-4" style={{ gap: 10 }}>
              <div className="kv-item">
                <div className="kv-label">True Label</div>
                <div className="kv-val mono" style={{ fontSize: 12.5 }}>{ex.true_label}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Attack Stage</div>
                <div className="kv-val">{ex.stage}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Predicted Attack Prob</div>
                <div className="kv-val mono" style={{ color: ex.predicted_attack_prob >= 0.5 ? '#f87171' : '#34d399' }}>
                  {fmtPct(ex.predicted_attack_prob)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">SHAP Base Value</div>
                <div className="kv-val mono">{ex.base_value}</div>
              </div>
            </div>
            <ShapDivergingChart contributions={ex.top_contributions} height={270} showTable={true} />
          </div>
        ) : (
          <EmptyState title="No local SHAP examples available" />
        )}
      </div>

      {/* PyTorch Temporal Gradient Saliency */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              PyTorch Temporal World Model — Gradient Saliency
              {fc && <span className="badge badge-violet">{fc.model_arch.toUpperCase()}</span>}
            </div>
            <div className="card-sub">
              {fc
                ? `Input-gradient × value attribution across the 15-minute lookback window at ${fc.timestamp}`
                : 'Temporal input saliency over behavioral window signals'}
            </div>
          </div>
        </div>
        {fcErr ? (
          <NoticeBanner variant="warn">Temporal saliency unavailable: {fcErr}</NoticeBanner>
        ) : !fc ? (
          <LoadingState message="Computing temporal gradient saliency..." />
        ) : (
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <BarChart data={fc.feature_saliency} margin={{ top: 8, right: 12, left: -12, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                <XAxis
                  dataKey="feature"
                  tick={{ fill: '#b4c0d3', fontSize: 10 }}
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  height={62}
                />
                <YAxis tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(4)} />} />
                <Bar dataKey="contribution" name="Relative Saliency" fill="#38bdf8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
};
