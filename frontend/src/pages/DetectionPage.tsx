import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { ArrowRight, BrainCircuit, Search } from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { computeCategoryBreakdown } from '../services/analytics';
import { fmtNum, fmtPct, fmtTime, protocolName, shortTs } from '../services/formatters';
import type {
  DetectFlowResponse,
  DetectionSamplesResponse,
  LiveAlert,
} from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { AiPredictionBadge } from '../components/StatusBadge';
import { AlertTable } from '../components/AlertTable';
import { AlertDetailDrawer } from '../components/AlertDetailDrawer';
import { SeverityChart } from '../components/SeverityChart';
import { ChartTooltip } from '../components/ChartTooltip';
import { EmptyState, ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';

const STAGES = ['', 'Benign', 'Reconnaissance', 'BruteForce', 'DoS_DDoS', 'WebAttack', 'Bot_Infiltration'];

export const DetectionPage: React.FC<{ onNavigate?: (page: string) => void }> = ({ onNavigate }) => {
  const { snapshot: live, liveMitre } = useLiveData();
  const [tab, setTab] = useState<'live' | 'dataset'>('live');
  const [selectedAlert, setSelectedAlert] = useState<LiveAlert | null>(null);
  const [aiSearch, setAiSearch] = useState('');
  const [aiFilter, setAiFilter] = useState<'ALL' | 'ATTACK' | 'NORMAL' | 'UNSUPPORTED'>('ALL');

  const [stage, setStage] = useState<string>('');
  const [payload, setPayload] = useState<DetectionSamplesResponse | null>(null);
  const [detErr, setDetErr] = useState<string | null>(null);
  const [loadingDet, setLoadingDet] = useState(false);
  const [selected, setSelected] = useState<DetectFlowResponse | null>(null);
  const [selectedSampleIdx, setSelectedSampleIdx] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [inspectErr, setInspectErr] = useState<string | null>(null);

  const loadSamples = useCallback(() => {
    setLoadingDet(true);
    setDetErr(null);
    api
      .detectionSamples(stage || undefined, 40)
      .then(setPayload)
      .catch((e) => setDetErr(e?.message || 'Failed to load CIC-IDS2017 detection samples'))
      .finally(() => setLoadingDet(false));
  }, [stage]);

  useEffect(() => {
    if (tab !== 'dataset') return;
    loadSamples();
  }, [tab, loadSamples]);

  const inspectFlow = async (sampleIdx: number) => {
    setBusy(true);
    setInspectErr(null);
    setSelectedSampleIdx(sampleIdx);
    try {
      const res = await api.detectFlow(sampleIdx);
      setSelected(res);
    } catch (e: any) {
      setInspectErr(e?.message || 'Single-flow inference failed');
    } finally {
      setBusy(false);
    }
  };

  const alerts = live?.rule_detection?.alerts || [];
  const flows = live?.recent_flows || [];
  const aiCum = live?.ai_classification?.cumulative;
  const anomaly = live?.anomaly_detection;

  const mitreByAlert = useMemo(() => {
    const map = new Map();
    for (const m of liveMitre?.mappings || []) {
      map.set(m.alert_id, m);
    }
    return map;
  }, [liveMitre]);

  const categoryData = useMemo(() => computeCategoryBreakdown(alerts), [alerts]);

  const filteredFlows = useMemo(() => {
    const q = aiSearch.trim().toLowerCase();
    return flows.filter((f) => {
      const pred = (f.ai_prediction || 'UNSUPPORTED').toUpperCase();
      if (aiFilter !== 'ALL' && pred !== aiFilter) return false;
      if (q) {
        const hay = `${f.src_ip} ${f.dst_ip} ${f.protocol} ${f.stage || ''} ${f.reason || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [flows, aiSearch, aiFilter]);

  const rows = payload?.samples || [];
  const correct = rows.filter((r) => r.is_correct).length;

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
          Live Detections &amp; Alert Triage
        </button>
        <button className={`tab-btn ${tab === 'dataset' ? 'active' : ''}`} onClick={() => setTab('dataset')}>
          Dataset Classifier (CIC-IDS2017)
        </button>
      </div>

      {tab === 'live' && (
        <>
          <div className="grid-3">
            <KpiCard
              label="Rule-Based Engine"
              value={fmtNum(live?.rule_detection?.active_alert_count || 0)}
              valueColor={(live?.rule_detection?.active_alert_count || 0) > 0 ? 'var(--status-crit)' : undefined}
              foot={`Active alerts · ${fmtNum(live?.rule_detection?.cumulative_alert_count || 0)} total (RULE_BASED)`}
              tone={(live?.rule_detection?.active_alert_count || 0) > 0 ? 'crit' : 'ok'}
            />
            <KpiCard
              label="AI Model (CIC-IDS2017)"
              value={fmtNum(aiCum?.ai_attack_flows || 0)}
              valueColor="var(--accent-blue)"
              foot={`Normal: ${fmtNum(aiCum?.ai_normal_flows || 0)} · Unavailable: ${fmtNum(aiCum?.ai_unavailable_flows || 0)}`}
              tone="blue"
            />
            <KpiCard
              label="Unknown Activity (Isolation Forest)"
              value="Not Implemented"
              valueSize={18}
              valueColor="var(--text-muted)"
              foot={`${anomaly?.status || 'NOT_IMPLEMENTED'} — architecture stub only`}
            />
          </div>

          {/* Severity + Category Distribution */}
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">Alert Severity Distribution</div>
                  <div className="card-sub">Session alerts grouped by rule severity</div>
                </div>
              </div>
              <SeverityChart alerts={alerts} height={190} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">Alerts by Detection Category</div>
                  <div className="card-sub">Frequency of triggered deterministic rules</div>
                </div>
              </div>
              {categoryData.length === 0 ? (
                <EmptyState
                  title="No rule categories triggered"
                  description="Category counts populate from live RULE_BASED alerts."
                />
              ) : (
                <div style={{ width: '100%', height: 215 }}>
                  <ResponsiveContainer>
                    <BarChart
                      data={categoryData}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 10, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" horizontal={false} />
                      <XAxis type="number" allowDecimals={false} tick={{ fill: '#7c8ba4', fontSize: 10.5 }} />
                      <YAxis
                        type="category"
                        dataKey="category"
                        width={165}
                        tick={{ fill: '#b4c0d3', fontSize: 10.5, fontFamily: 'var(--font-mono)' }}
                      />
                      <Tooltip content={<ChartTooltip />} />
                      <Bar dataKey="count" name="Total Alerts" fill="#f59e0b" radius={[0, 4, 4, 0]} isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Section 1: Rule-Based Alerts (Strictly Separated) */}
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">
                  Rule-Based Suspicious Activity Alerts
                  <span className="badge badge-warn">RULE_BASED</span>
                </div>
                <div className="card-sub">
                  Deterministic detections with evidence &amp; MITRE ATT&amp;CK context where supported. Click a row to inspect.
                </div>
              </div>
              {onNavigate && (
                <button className="btn btn-sm" onClick={() => onNavigate('mitre')}>
                  MITRE Matrix <ArrowRight size={12} />
                </button>
              )}
            </div>
            <AlertTable
              alerts={alerts}
              mitreByAlert={mitreByAlert}
              selectedAlertId={selectedAlert?.alert_id}
              onSelectAlert={setSelectedAlert}
              maxRows={50}
            />
          </div>

          {/* Section 2: AI Flow Predictions (Strictly Separated) */}
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">
                  AI Model Flow Predictions
                  <span className="badge badge-cyan">CIC-IDS2017 MODEL</span>
                </div>
                <div className="card-sub">
                  Unsupported flows (&lt;2 packets or ICMP) are shown as AI Unavailable — never counted as Normal
                </div>
              </div>
              <div className="controls-row">
                <div className="input-icon-wrap" style={{ minWidth: 175 }}>
                  <Search size={13} />
                  <input
                    className="input"
                    placeholder="Filter IP, stage..."
                    value={aiSearch}
                    onChange={(e) => setAiSearch(e.target.value)}
                  />
                </div>
                <select
                  className="select"
                  value={aiFilter}
                  onChange={(e) => setAiFilter(e.target.value as any)}
                >
                  <option value="ALL">All Predictions</option>
                  <option value="ATTACK">Attack</option>
                  <option value="NORMAL">Normal</option>
                  <option value="UNSUPPORTED">AI Unavailable</option>
                </select>
              </div>
            </div>

            {filteredFlows.length === 0 ? (
              <EmptyState
                title={flows.length === 0 ? 'No live flows scored yet' : 'No flows match current filter'}
                description="Live AI predictions appear once packet capture scores compatible TCP/UDP flows."
              />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Source → Destination</th>
                      <th>Proto</th>
                      <th>AI Prediction</th>
                      <th className="text-right">Confidence</th>
                      <th>Stage</th>
                      <th>Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredFlows.slice(0, 40).map((f) => {
                      const pred = f.ai_prediction || 'UNSUPPORTED';
                      return (
                        <tr
                          key={f.flow_id}
                          className={pred === 'ATTACK' ? 'row-flagged' : undefined}
                        >
                          <td className="mono">{fmtTime(f.timestamp)}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port}
                          </td>
                          <td className="mono">{f.protocol}</td>
                          <td>
                            <AiPredictionBadge prediction={pred} />
                          </td>
                          <td className="text-right mono">
                            {f.confidence !== null && f.confidence !== undefined
                              ? `${(f.confidence * 100).toFixed(1)}%`
                              : '—'}
                          </td>
                          <td style={{ fontSize: 12 }}>{f.stage || '—'}</td>
                          <td className="text-muted" style={{ fontSize: 11.5 }}>
                            {f.ood_flag ? 'OOD warning · ' : ''}
                            {f.reason || (pred === 'UNSUPPORTED' ? 'Schema incomplete (<2 pkts)' : '—')}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <NoticeBanner variant="info">
            <strong>Unknown Activity Detection Roadmap:</strong>{' '}
            {anomaly?.description ||
              'Architecture is prepared for future Isolation Forest anomaly detection, but no model is trained or active yet.'}
          </NoticeBanner>

          <AlertDetailDrawer
            alert={selectedAlert}
            mitre={selectedAlert ? mitreByAlert.get(selectedAlert.alert_id) : null}
            onClose={() => setSelectedAlert(null)}
          />
        </>
      )}

      {tab === 'dataset' && (
        <>
          <div className="grid-4">
            <KpiCard
              label="Binary Detector"
              value={payload?.model_binary || '—'}
              valueSize={18}
              valueColor="var(--accent-blue)"
              foot="CIC-IDS2017 flow model"
              tone="blue"
            />
            <KpiCard
              label="Stage Classifier"
              value={payload?.model_stage || '—'}
              valueSize={18}
              foot="6 attack stage classes"
            />
            <KpiCard
              label="Sample Accuracy"
              value={rows.length ? fmtPct(correct / rows.length) : '—'}
              foot={`${correct} / ${rows.length} real flows`}
              tone="ok"
            />
            <KpiCard
              label="Filtered Pool"
              value={fmtNum(payload?.total_available || 0)}
              foot="deduplicated records"
            />
          </div>

          {inspectErr && <NoticeBanner variant="error">{inspectErr}</NoticeBanner>}

          {selected && (
            <div className="card card-accent">
              <div className="card-header">
                <div>
                  <div className="card-title">
                    Single-Flow Inference — {shortTs(selected.timestamp)}
                    {selectedSampleIdx !== null && (
                      <span className="badge badge-muted">sample #{selectedSampleIdx}</span>
                    )}
                  </div>
                  <div className="card-sub">
                    Ground truth: <span className="mono">{selected.true_label}</span> ({selected.true_stage})
                  </div>
                </div>
                <div className="controls-row">
                  {onNavigate && (
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => onNavigate('explainability')}
                    >
                      <BrainCircuit size={12} /> Open SHAP Explorer
                    </button>
                  )}
                  <button className="btn btn-sm" onClick={() => setSelected(null)}>
                    Dismiss
                  </button>
                </div>
              </div>
              <div className="grid-3">
                <div className="kv-item">
                  <div className="kv-label">Prediction</div>
                  <div style={{ marginTop: 6, display: 'flex', gap: 8, alignItems: 'center' }}>
                    <AiPredictionBadge prediction={selected.predicted_label} />
                    <span className="mono" style={{ fontWeight: 700 }}>
                      {fmtPct(selected.attack_probability)}
                    </span>
                  </div>
                  <div className="field-hint" style={{ marginTop: 5 }}>
                    Stage: {selected.predicted_stage}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Top Stage Probabilities</div>
                  <div className="mono" style={{ marginTop: 6, fontSize: 11.5, display: 'flex', flexDirection: 'column', gap: 3 }}>
                    {Object.entries(selected.stage_probabilities || {})
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 3)
                      .map(([k, v]) => (
                        <div key={k} style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span>{k}</span>
                          <span>{fmtPct(v)}</span>
                        </div>
                      ))}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">MITRE ATT&amp;CK Mapping</div>
                  {selected.mitre_mapping?.assigned ? (
                    <div style={{ marginTop: 6, fontSize: 11.5, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      {selected.mitre_mapping.techniques.map((t) => (
                        <div key={t.technique_id}>
                          <span className="badge badge-violet">{t.technique_id}</span>{' '}
                          <span>{t.technique_name}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="field-hint" style={{ marginTop: 6 }}>
                      {selected.mitre_mapping?.reason || 'No technique assigned'}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {detErr ? (
            <ErrorState
              title="Unable to load detection samples"
              message={detErr}
              onRetry={loadSamples}
            />
          ) : loadingDet ? (
            <LoadingState message="Running CIC-IDS2017 flow detector on sample pool..." />
          ) : (
            <div className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">CIC-IDS2017 Real Flow Records</div>
                  <div className="card-sub">
                    Run live <span className="mono">POST /api/detect</span> inference on saved sample flows
                  </div>
                </div>
                <select
                  className="select"
                  value={stage}
                  onChange={(e) => setStage(e.target.value)}
                  aria-label="Filter by stage"
                >
                  {STAGES.map((s) => (
                    <option key={s} value={s}>
                      {s || 'All Stages'}
                    </option>
                  ))}
                </select>
              </div>
              {rows.length === 0 ? (
                <EmptyState title="No flow samples found for selected stage" />
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Timestamp</th>
                        <th>Dst Port</th>
                        <th>Proto</th>
                        <th className="text-right">Bytes/s</th>
                        <th>True Label</th>
                        <th>Predicted</th>
                        <th className="text-right">Prob</th>
                        <th>Pred Stage</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((r) => (
                        <tr
                          key={r.sample_index}
                          className={selectedSampleIdx === r.sample_index ? 'row-selected' : undefined}
                        >
                          <td className="mono text-muted">{r.sample_index}</td>
                          <td className="mono">{shortTs(r.timestamp)}</td>
                          <td className="mono">{r.dst_port}</td>
                          <td className="mono">{protocolName(r.protocol)}</td>
                          <td className="text-right mono">{fmtNum(r.flow_bytes_s, 1)}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{r.true_label}</td>
                          <td>
                            <AiPredictionBadge prediction={r.predicted_binary} />
                          </td>
                          <td className="text-right mono">{fmtPct(r.attack_probability)}</td>
                          <td>{r.predicted_stage}</td>
                          <td>
                            <button
                              className="btn btn-sm"
                              disabled={busy}
                              onClick={() => inspectFlow(r.sample_index)}
                            >
                              Inspect
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
};
