import React, { useEffect, useState } from 'react';
import { api, fmtNum, fmtPct, shortTs } from '../services/api';
import { MitrePage } from './MitrePage';
import { ModelPerformancePage } from './ModelPerformancePage';
import { ExplainabilityPage } from './ExplainabilityPage';

const STAGES = ['', 'Benign', 'Reconnaissance', 'BruteForce', 'DoS_DDoS', 'WebAttack', 'Bot_Infiltration'];

function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleTimeString([], { hour12: false });
  } catch {
    return iso.slice(11, 19);
  }
}

export const DetectionPage: React.FC = () => {
  const [tab, setTab] = useState<'live' | 'dataset' | 'mitre' | 'benchmarks'>('live');
  const [benchSub, setBenchSub] = useState<'metrics' | 'shap'>('metrics');

  const [live, setLive] = useState<any>(null);
  const [liveMitre, setLiveMitre] = useState<any>(null);
  const [stage, setStage] = useState<string>('');
  const [payload, setPayload] = useState<any>(null);
  const [selected, setSelected] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (tab !== 'live') return;
    const load = () => {
      api.liveStatus().then(setLive).catch(() => null);
      api.liveMitre().then(setLiveMitre).catch(() => null);
    };
    load();
    const id = window.setInterval(load, 3000);
    return () => window.clearInterval(id);
  }, [tab]);

  useEffect(() => {
    if (tab !== 'dataset') return;
    api.detectionSamples(stage || undefined, 40).then(setPayload);
  }, [tab, stage]);

  const inspectFlow = async (sampleIdx: number) => {
    setBusy(true);
    try {
      const res = await api.detectFlow(sampleIdx);
      setSelected(res);
    } finally {
      setBusy(false);
    }
  };

  const alerts: any[] = live?.rule_detection?.alerts || [];
  const flows: any[] = live?.recent_flows || [];
  const aiCum = live?.ai_classification?.cumulative || {};
  const anomaly = live?.anomaly_detection || {};
  const mitreByAlert = new Map<string, any>(
    ((liveMitre?.mappings || []) as any[]).map((m: any) => [m.alert_id, m])
  );

  const rows = payload?.samples || [];
  const correct = rows.filter((r: any) => r.is_correct).length;

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
          Live Detections
        </button>
        <button className={`tab-btn ${tab === 'dataset' ? 'active' : ''}`} onClick={() => setTab('dataset')}>
          Dataset Classifier
        </button>
        <button className={`tab-btn ${tab === 'mitre' ? 'active' : ''}`} onClick={() => setTab('mitre')}>
          MITRE ATT&amp;CK
        </button>
        <button className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`} onClick={() => setTab('benchmarks')}>
          Models &amp; Explainability
        </button>
      </div>

      {tab === 'live' && (
        <>
          <div className="grid-3">
            <div className="card">
              <div className="kpi-label">Rule-Based Engine</div>
              <div className="kpi-value">{fmtNum(live?.rule_detection?.active_alert_count || 0)}</div>
              <div className="kpi-foot">Active alerts · {fmtNum(live?.rule_detection?.cumulative_alert_count || 0)} total (RULE_BASED)</div>
            </div>
            <div className="card">
              <div className="kpi-label">AI Model (CIC-IDS2017)</div>
              <div className="kpi-value" style={{ color: 'var(--accent-blue)' }}>
                {fmtNum(aiCum.ai_attack_flows || 0)}
              </div>
              <div className="kpi-foot">
                Normal: {fmtNum(aiCum.ai_normal_flows || 0)} · Unavailable: {fmtNum(aiCum.ai_unavailable_flows || 0)}
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Unknown Activity (Isolation Forest)</div>
              <div className="kpi-value" style={{ fontSize: 18, color: 'var(--text-muted)' }}>
                Not Implemented
              </div>
              <div className="kpi-foot">{anomaly.status || 'NOT_IMPLEMENTED'} — architecture stub only</div>
            </div>
          </div>

          {/* Section 1: Rule-Based Alerts (Strictly Separated) */}
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  Rule-Based Suspicious Activity Alerts
                  <span className="badge badge-warn">RULE_BASED</span>
                </div>
                <div className="card-sub">Evidence-based deterministic detections with MITRE ATT&amp;CK context where supported</div>
              </div>
            </div>
            {alerts.length === 0 ? (
              <div className="state-box">No rule-based alerts recorded yet.</div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Category</th>
                      <th>Source IP</th>
                      <th>Destination IP</th>
                      <th>Rule-Based Evidence</th>
                      <th>MITRE Context</th>
                    </tr>
                  </thead>
                  <tbody>
                    {alerts.slice(0, 25).map((a: any) => {
                      const mitre = mitreByAlert.get(a.alert_id);
                      return (
                        <tr key={a.alert_id} className={a.active ? 'row-flagged' : undefined}>
                          <td className="mono">{fmtTime(a.last_seen || a.timestamp)}</td>
                          <td>
                            <div className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>{a.detection_category}</div>
                            <span className={a.severity === 'CRITICAL' ? 'badge badge-crit' : a.severity === 'HIGH' ? 'badge badge-high' : 'badge badge-warn'}>
                              {a.severity}
                            </span>
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{a.source_ip}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{a.destination_ip}{a.destination_port ? `:${a.destination_port}` : ''}</td>
                          <td style={{ fontSize: 12, maxWidth: 360 }}>{a.detection_reason}</td>
                          <td style={{ fontSize: 11.5 }}>
                            {mitre ? (
                              <div>
                                <span className="badge badge-cyan">{mitre.technique_id}</span>
                                <div style={{ marginTop: 3, color: 'var(--text-secondary)' }}>{mitre.technique_name}</div>
                              </div>
                            ) : (
                              <span style={{ color: 'var(--text-muted)' }}>No technique assigned</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Section 2: AI Flow Predictions (Strictly Separated) */}
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  AI Model Flow Predictions
                  <span className="badge badge-cyan">CIC-IDS2017 MODEL</span>
                </div>
                <div className="card-sub">Unsupported flows (&lt;2 packets or ICMP) are shown as AI Unavailable — never counted as Normal</div>
              </div>
            </div>
            {flows.length === 0 ? (
              <div className="state-box">No live flows scored yet.</div>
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
                    {flows.slice(0, 30).map((f: any) => {
                      const pred = f.ai_prediction || 'UNSUPPORTED';
                      return (
                        <tr key={f.flow_id}>
                          <td className="mono">{fmtTime(f.timestamp)}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port}
                          </td>
                          <td className="mono">{f.protocol}</td>
                          <td>
                            <span className={pred === 'ATTACK' ? 'badge badge-crit' : pred === 'NORMAL' ? 'badge badge-ok' : 'badge badge-muted'}>
                              {pred === 'UNSUPPORTED' ? 'AI Unavailable' : pred}
                            </span>
                          </td>
                          <td className="text-right mono">
                            {f.confidence !== null && f.confidence !== undefined ? `${(f.confidence * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td style={{ fontSize: 12 }}>{f.stage || '—'}</td>
                          <td style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                            {f.ood_flag ? 'OOD warning · ' : ''}{f.reason || (pred === 'UNSUPPORTED' ? 'Schema incomplete (<2 pkts)' : '—')}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="notice notice-info">
            <div>
              <strong>Unknown Activity Detection Roadmap:</strong>{' '}
              {anomaly.description || 'Architecture is prepared for future Isolation Forest anomaly detection, but no model is trained or active yet.'}
            </div>
          </div>
        </>
      )}

      {tab === 'dataset' && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="kpi-label">Binary Detector</div>
              <div className="kpi-value" style={{ fontSize: 19, color: 'var(--accent-blue)' }}>{payload?.model_binary || '—'}</div>
              <div className="kpi-foot">CIC-IDS2017 flow model</div>
            </div>
            <div className="card">
              <div className="kpi-label">Stage Classifier</div>
              <div className="kpi-value" style={{ fontSize: 19 }}>{payload?.model_stage || '—'}</div>
              <div className="kpi-foot">6 attack stage classes</div>
            </div>
            <div className="card">
              <div className="kpi-label">Sample Accuracy</div>
              <div className="kpi-value">{rows.length ? fmtPct(correct / rows.length) : '—'}</div>
              <div className="kpi-foot">{correct} / {rows.length} real flows</div>
            </div>
            <div className="card">
              <div className="kpi-label">Filtered Pool</div>
              <div className="kpi-value">{fmtNum(payload?.total_available || 0)}</div>
              <div className="kpi-foot">deduplicated records</div>
            </div>
          </div>

          {selected && (
            <div className="card" style={{ borderColor: 'var(--accent-blue-border)' }}>
              <div className="card-header">
                <div>
                  <div className="card-title">Single-Flow Inference — {shortTs(selected.timestamp)}</div>
                  <div className="card-sub">Ground truth: <span className="mono">{selected.true_label}</span> ({selected.true_stage})</div>
                </div>
                <button className="btn" onClick={() => setSelected(null)}>Dismiss</button>
              </div>
              <div className="grid-3">
                <div>
                  <div className="kpi-label">Prediction</div>
                  <div style={{ marginTop: 6, display: 'flex', gap: 8, alignItems: 'center' }}>
                    <span className={selected.predicted_label === 'ATTACK' ? 'badge badge-crit' : 'badge badge-ok'}>
                      {selected.predicted_label}
                    </span>
                    <span className="mono">{fmtPct(selected.attack_probability)}</span>
                  </div>
                  <div className="kpi-foot">Stage: {selected.predicted_stage}</div>
                </div>
                <div>
                  <div className="kpi-label">Top Stage Probabilities</div>
                  <div className="mono" style={{ marginTop: 6, fontSize: 12 }}>
                    {Object.entries(selected.stage_probabilities || {})
                      .sort((a: any, b: any) => b[1] - a[1])
                      .slice(0, 3)
                      .map(([k, v]: any) => (
                        <div key={k}>{k}: {fmtPct(v)}</div>
                      ))}
                  </div>
                </div>
                <div>
                  <div className="kpi-label">MITRE ATT&amp;CK</div>
                  {selected.mitre_mapping?.assigned ? (
                    <div style={{ marginTop: 6, fontSize: 12 }}>
                      {selected.mitre_mapping.techniques.map((t: any) => (
                        <div key={t.technique_id}>
                          <span className="badge badge-cyan">{t.technique_id}</span> {t.technique_name}
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="kpi-foot">{selected.mitre_mapping?.reason || 'No technique assigned'}</div>
                  )}
                </div>
              </div>
            </div>
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">CIC-IDS2017 Real Flow Records</div>
                <div className="card-sub">Run live POST /api/detect inference on saved sample flows</div>
              </div>
              <select className="select" value={stage} onChange={(e) => setStage(e.target.value)}>
                {STAGES.map((s) => (
                  <option key={s} value={s}>{s || 'All Stages'}</option>
                ))}
              </select>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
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
                  {rows.map((r: any) => (
                    <tr key={r.sample_index}>
                      <td className="mono">{shortTs(r.timestamp)}</td>
                      <td className="mono">{r.dst_port}</td>
                      <td className="mono">{r.protocol === 6 ? 'TCP' : r.protocol === 17 ? 'UDP' : r.protocol}</td>
                      <td className="text-right mono">{fmtNum(r.flow_bytes_s, 1)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{r.true_label}</td>
                      <td>
                        <span className={r.predicted_binary === 'ATTACK' ? 'badge badge-crit' : 'badge badge-ok'}>
                          {r.predicted_binary}
                        </span>
                      </td>
                      <td className="text-right mono">{fmtPct(r.attack_probability)}</td>
                      <td>{r.predicted_stage}</td>
                      <td>
                        <button className="btn" disabled={busy} onClick={() => inspectFlow(r.sample_index)}>Inspect</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {tab === 'mitre' && <MitrePage />}

      {tab === 'benchmarks' && (
        <div className="stack-16">
          <div className="controls-row">
            <button className={`btn ${benchSub === 'metrics' ? 'btn-primary' : ''}`} onClick={() => setBenchSub('metrics')}>
              Model Benchmarks &amp; Calibration
            </button>
            <button className={`btn ${benchSub === 'shap' ? 'btn-primary' : ''}`} onClick={() => setBenchSub('shap')}>
              Explainability (SHAP)
            </button>
          </div>
          {benchSub === 'metrics' ? <ModelPerformancePage /> : <ExplainabilityPage />}
        </div>
      )}
    </div>
  );
};
