import React, { useCallback, useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { RefreshCw, ShieldCheck, Play, RotateCcw, Database } from 'lucide-react';
import { api, fmtNum } from '../services/api';
import { KpiCard } from '../components/KpiCard';
import { EmptyState, NoticeBanner } from '../components/StateViews';

type TabKey = 'intelligence' | 'unknown' | 'predictive' | 'learning' | 'events';

export const AdaptiveDefencePage: React.FC<{ initialTab?: TabKey }> = ({ initialTab = 'intelligence' }) => {
  const [tab, setTab] = useState<TabKey>(initialTab);
  const [win, setWin] = useState<string>('15m');
  const [msg, setMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const [intel, setIntel] = useState<any>(null);
  const [freq, setFreq] = useState<any>(null);
  const [patterns, setPatterns] = useState<any>(null);
  const [unknown, setUnknown] = useState<any>(null);
  const [drift, setDrift] = useState<any>(null);
  const [advFc, setAdvFc] = useState<any>(null);
  const [learning, setLearning] = useState<any>(null);
  const [samples, setSamples] = useState<any>(null);
  const [models, setModels] = useState<any>(null);
  const [deployments, setDeployments] = useState<any>(null);
  const [prod, setProd] = useState<any>(null);
  const [events, setEvents] = useState<any>(null);
  const [audit, setAudit] = useState<any>(null);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  const loadTab = useCallback(async () => {
    try {
      if (tab === 'intelligence') {
        const [s, f, p] = await Promise.all([
          api.attacksSummary(win),
          api.attacksFrequency(win === 'realtime' ? '15m' : win),
          api.attacksPatterns(30),
        ]);
        setIntel(s);
        setFreq(f);
        setPatterns(p);
      } else if (tab === 'unknown') {
        setUnknown(await api.attacksUnknown(80));
      } else if (tab === 'predictive') {
        const [d, fc] = await Promise.all([api.driftStatus(), api.forecastAdvanced('cross_day')]);
        setDrift(d);
        setAdvFc(fc);
      } else if (tab === 'learning') {
        const [l, sm, mc, dp, pr] = await Promise.all([
          api.learningStatus(),
          api.learningSamples(undefined, 50),
          api.modelsCompare(),
          api.modelsDeployments(25),
          api.modelsProduction(),
        ]);
        setLearning(l);
        setSamples(sm);
        setModels(mc);
        setDeployments(dp);
        setProd(pr);
      } else if (tab === 'events') {
        const [ev, au] = await Promise.all([api.attacksEvents({ limit: 80 }), api.auditLogs(40)]);
        setEvents(ev);
        setAudit(au);
      }
    } catch (e: any) {
      setMsg({ kind: 'err', text: e?.message || String(e) });
    }
  }, [tab, win]);

  useEffect(() => {
    loadTab();
  }, [loadTab]);

  const runAction = async (fn: () => Promise<any>, okText: string) => {
    setBusy(true);
    setMsg(null);
    try {
      await fn();
      setMsg({ kind: 'ok', text: okText });
      await loadTab();
    } catch (e: any) {
      setMsg({ kind: 'err', text: e?.message || String(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <div className="card-title">Adaptive Defence &amp; Autonomous Learning Platform</div>
            <div className="card-sub">
              Persistent SQLite WAL telemetry · Benign-only IsolationForest · Concept Drift · Gated Retraining &amp; Atomic Rollback
            </div>
          </div>
          <button className="btn btn-sm" disabled={busy} onClick={loadTab}>
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
        <div className="tabs">
          <button className={`tab-btn ${tab === 'intelligence' ? 'active' : ''}`} onClick={() => setTab('intelligence')}>
            Attack Intelligence
          </button>
          <button className={`tab-btn ${tab === 'unknown' ? 'active' : ''}`} onClick={() => setTab('unknown')}>
            Unknown Detection
          </button>
          <button className={`tab-btn ${tab === 'predictive' ? 'active' : ''}`} onClick={() => setTab('predictive')}>
            Predictive &amp; Drift
          </button>
          <button className={`tab-btn ${tab === 'learning' ? 'active' : ''}`} onClick={() => setTab('learning')}>
            Autonomous Learning
          </button>
          <button className={`tab-btn ${tab === 'events' ? 'active' : ''}`} onClick={() => setTab('events')}>
            Event History &amp; Audit
          </button>
        </div>
      </div>

      {msg && (
        <NoticeBanner variant={msg.kind === 'ok' ? 'ok' : 'error'}>
          {msg.text}
        </NoticeBanner>
      )}

      {tab === 'intelligence' && (
        <>
          <div className="controls-row">
            {['realtime', '1m', '5m', '15m', '1h', '24h'].map((w) => (
              <button key={w} className={`btn btn-sm ${win === w ? 'btn-primary' : ''}`} onClick={() => setWin(w)}>
                {w}
              </button>
            ))}
          </div>
          {intel && (
            <>
              <div className="grid-4">
                <KpiCard label="Confirmed Attacks" value={fmtNum(intel.confirmed_attacks)} foot="Verified provenance ONLY" tone={intel.confirmed_attacks > 0 ? 'crit' : 'ok'} />
                <KpiCard label="Suspected Attacks" value={fmtNum(intel.suspected_attacks)} foot="Unverified rule/AI alerts" tone="warn" />
                <KpiCard label="Unknown Activity" value={fmtNum(intel.unknown_activity)} foot="Outliers / anomalies" tone="blue" />
                <KpiCard label="Benign Flows" value={fmtNum(intel.benign_traffic)} foot={`Trend: ${intel.trend?.direction} (${intel.trend?.delta_pct}%)`} tone="ok" />
              </div>
              <div className="grid-4">
                <KpiCard label="Freq / Min" value={String(intel.attack_frequency_per_minute)} foot={`Freq / Hr: ${intel.attack_frequency_per_hour}`} />
                <KpiCard label="Peak / Min" value={fmtNum(intel.peak_activity?.count_per_minute || 0)} foot={intel.peak_activity?.minute_iso ? String(intel.peak_activity.minute_iso).slice(11, 19) : 'None'} />
                <KpiCard label="Unique Src / Dst" value={`${intel.unique_suspicious_source_ips} / ${intel.unique_affected_destination_ips}`} foot="Suspicious IPs" />
                <KpiCard label="Recurring Patterns" value={fmtNum(intel.repeated_pattern_count)} foot={`${intel.distinct_pattern_count} distinct groups`} />
              </div>
              <div className="grid-2">
                <div className="card">
                  <div className="card-header"><div className="card-title">Attack Frequency Timeline ({win})</div></div>
                  {(freq?.points || []).length === 0 ? (
                    <EmptyState title="No security events in this window" description="Start live monitoring to record persisted events." />
                  ) : (
                    <div style={{ width: '100%', height: 220 }}>
                      <ResponsiveContainer>
                        <LineChart data={freq.points}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                          <XAxis dataKey="label" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                          <YAxis allowDecimals={false} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="confirmed" name="Confirmed" stroke="#ef4444" strokeWidth={2} />
                          <Line type="monotone" dataKey="suspected" name="Suspected" stroke="#f59e0b" strokeWidth={2} />
                          <Line type="monotone" dataKey="unknown" name="Unknown" stroke="#38bdf8" strokeWidth={2} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
                <div className="card">
                  <div className="card-header"><div className="card-title">Top Recurring Patterns</div></div>
                  {(patterns?.patterns || []).length === 0 ? (
                    <EmptyState title="No correlated patterns yet" description="Repeated events sharing src/dst/protocol/category group automatically." />
                  ) : (
                    <div className="table-wrap">
                      <table>
                        <thead><tr><th>Pattern</th><th>Category</th><th>Src → Dst</th><th className="text-right">Count</th><th>Severity</th></tr></thead>
                        <tbody>
                          {patterns.patterns.slice(0, 10).map((p: any) => (
                            <tr key={p.group_id}>
                              <td className="mono">{p.group_id}</td>
                              <td className="mono" style={{ fontSize: 11 }}>{p.category}</td>
                              <td className="mono" style={{ fontSize: 11 }}>{p.source_ip} → {p.destination_ip}</td>
                              <td className="text-right mono">{p.event_count}</td>
                              <td><span className="badge badge-warn">{p.max_severity}</span></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </>
      )}

      {tab === 'unknown' && unknown && (
        <>
          <div className="grid-4">
            <KpiCard label="Detector Status" value={unknown.detector_status?.status || '—'} foot={unknown.detector_status?.model_version || 'No artifact'} tone="ok" />
            <KpiCard label="Offline ROC-AUC" value={unknown.detector_status?.metrics?.roc_auc?.toFixed(3) ?? '—'} foot={`PR-AUC: ${unknown.detector_status?.metrics?.pr_auc?.toFixed(3) ?? '—'}`} tone="blue" />
            <KpiCard label="Benign Val FPR" value={unknown.detector_status?.val_benign_fpr != null ? `${(unknown.detector_status.val_benign_fpr * 100).toFixed(1)}%` : '—'} foot={`Test FPR: ${unknown.detector_status?.metrics?.fpr != null ? (unknown.detector_status.metrics.fpr * 100).toFixed(1) + '%' : '—'}`} />
            <KpiCard label="Unknown Events" value={fmtNum(unknown.total || 0)} foot={`${(unknown.clusters || []).length} clusters`} tone="warn" />
          </div>
          <NoticeBanner variant="info">
            {unknown.detector_status?.description}
          </NoticeBanner>
          <div className="card">
            <div className="card-header"><div className="card-title">Unknown Suspicious Events</div></div>
            {(unknown.events || []).length === 0 ? (
              <EmptyState title="No unknown suspicious events recorded" description="Live flows flagged by IsolationForest+ZDistance or rules appear here as UNVERIFIED." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Time</th><th>Source → Dest</th><th>Proto</th><th>Method</th><th className="text-right">Score</th><th>Verification</th><th>Reason</th></tr></thead>
                  <tbody>
                    {unknown.events.slice(0, 30).map((ev: any) => (
                      <tr key={ev.event_id}>
                        <td className="mono">{String(ev.timestamp).slice(11, 19)}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.source_ip} → {ev.destination_ip}</td>
                        <td className="mono">{ev.protocol}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.detection_method}</td>
                        <td className="text-right mono">{ev.anomaly_score ?? '—'}</td>
                        <td><span className="badge badge-muted">{ev.verification_status}</span></td>
                        <td style={{ fontSize: 11.5 }}>{ev.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {tab === 'predictive' && (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Concept Drift Status ({drift?.severity || 'NORMAL'})</div>
                <div className="card-sub">{drift?.note || 'Drift alone is NOT proof of an attack.'}</div>
              </div>
              <button className="btn btn-primary btn-sm" disabled={busy} onClick={() => runAction(() => api.driftEvaluate(), 'Concept drift evaluation completed.')}>
                Run Drift Check
              </button>
            </div>
            <div className="grid-4">
              <KpiCard label="Drift Severity" value={drift?.severity || 'NORMAL'} foot={`Score: ${drift?.drift_score ?? 0}`} tone={drift?.severity === 'NORMAL' ? 'ok' : 'warn'} />
              <KpiCard label="Max Feature PSI" value={String(drift?.methods?.feature_max_psi ?? 0)} foot="vs CIC-IDS2017 ref" />
              <KpiCard label="Protocol JS Div" value={String(drift?.methods?.protocol_js_divergence ?? 0)} foot="Distribution shift" />
              <KpiCard label="Live History" value={`${advFc?.live_history_minutes ?? 0} / 15m`} foot={advFc?.live_ready_for_validated_forecast ? 'Ready' : 'Historical replay mode'} />
            </div>
          </div>
          {advFc && (
            <div className="grid-2">
              <div className="card">
                <div className="card-header"><div className="card-title">Traffic Volume Forecast (flows/min) — 1m/5m/15m/30m</div></div>
                <div style={{ width: '100%', height: 220 }}>
                  <ResponsiveContainer>
                    <BarChart data={advFc.traffic_forecasts}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                      <XAxis dataKey="horizon" tick={{ fill: '#7c8ba4', fontSize: 11 }} />
                      <YAxis tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="predicted_value" name="Predicted flows/min" fill="#38bdf8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="card">
                <div className="card-header"><div className="card-title">Attack Risk Forecast (probability) — 1m/5m/15m/30m</div></div>
                <div style={{ width: '100%', height: 220 }}>
                  <ResponsiveContainer>
                    <BarChart data={advFc.attack_forecasts}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                      <XAxis dataKey="horizon" tick={{ fill: '#7c8ba4', fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="predicted_value" name="Attack Risk Prob" fill="#f59e0b" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {tab === 'learning' && learning && (
        <>
          <div className="grid-4">
            <KpiCard label="Collected Samples" value={fmtNum(learning.sample_counts?.total || 0)} foot={`Unlabelled: ${learning.sample_counts?.UNLABELLED || 0}`} />
            <KpiCard label="Verified Attack" value={fmtNum(learning.sample_counts?.VERIFIED_ATTACK || 0)} foot={`Verified Benign: ${learning.sample_counts?.VERIFIED_BENIGN || 0}`} tone="ok" />
            <KpiCard label="Active Production" value={prod?.production_model?.model_id || '—'} valueSize={14} foot={prod?.production_model?.status || '—'} tone="blue" />
            <KpiCard label="Registered Models" value={fmtNum((models?.models || []).length)} foot={`${(deployments?.deployments || []).length} deployments`} />
          </div>
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Autonomous Candidate Training &amp; Safe Rollback</div>
                <div className="card-sub">{learning.safety_note}</div>
              </div>
              <div className="controls-row">
                <button className="btn btn-primary btn-sm" disabled={busy} onClick={() => runAction(() => api.startLearningTrain('cicids2017', false), 'Candidate training job queued (auto-promote disabled).')}>
                  <Play size={13} /> Train Candidate
                </button>
                <button className="btn btn-danger btn-sm" disabled={busy} onClick={() => runAction(() => api.rollbackModel('Operator rollback from Learning Centre'), 'Rolled back to previous known-good model.')}>
                  <RotateCcw size={13} /> Rollback Production
                </button>
              </div>
            </div>
            {(learning.jobs || []).length === 0 ? (
              <EmptyState title="No training jobs yet" description="Launch a candidate job above to evaluate against the untouched chronological holdout." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Job ID</th><th>Status</th><th>Dataset</th><th>Progress</th><th>Candidate</th><th>Message</th></tr></thead>
                  <tbody>
                    {learning.jobs.map((j: any) => (
                      <tr key={j.job_id}>
                        <td className="mono">{j.job_id}</td>
                        <td><span className="badge badge-cyan">{j.status}</span></td>
                        <td className="mono">{j.dataset_origin}</td>
                        <td className="mono">{j.progress_pct}%</td>
                        <td className="mono" style={{ fontSize: 11 }}>{j.candidate_model_id || '—'}</td>
                        <td style={{ fontSize: 11.5 }}>{j.message || j.error}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          <div className="card">
            <div className="card-header"><div className="card-title">Model Lifecycle Registry &amp; Comparison</div></div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Model ID</th><th>Status</th><th>Family</th><th>Dataset</th><th className="text-right">F1</th><th className="text-right">FPR</th><th>Action</th></tr></thead>
                <tbody>
                  {(models?.models || []).slice(0, 15).map((m: any) => (
                    <tr key={m.model_id}>
                      <td className="mono" style={{ fontSize: 11 }}>{m.model_id}</td>
                      <td><span className={m.status === 'PRODUCTION' ? 'badge badge-ok' : m.status === 'REJECTED' ? 'badge badge-crit' : 'badge badge-muted'}>{m.status}</span></td>
                      <td>{m.model_family}</td>
                      <td className="mono">{m.dataset_origin}</td>
                      <td className="text-right mono">{m.metrics?.f1 ?? '—'}</td>
                      <td className="text-right mono">{m.metrics?.fpr ?? '—'}</td>
                      <td>
                        {m.status === 'APPROVED' && (
                          <button className="btn btn-sm btn-primary" disabled={busy} onClick={() => runAction(() => api.promoteModel(m.model_id), `Promoted ${m.model_id}`)}>
                            <ShieldCheck size={12} /> Promote
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="card">
            <div className="card-header"><div className="card-title">Collected Samples (Anti-Poisoning Queue)</div></div>
            {(samples?.samples || []).length === 0 ? (
              <EmptyState title="No collected live samples yet" description="Unverified live anomalies and attack candidates appear here as UNLABELLED." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Sample ID</th><th>Status</th><th>Category</th><th>Method</th><th>Provenance</th><th>Verify</th></tr></thead>
                  <tbody>
                    {samples.samples.slice(0, 15).map((s: any) => (
                      <tr key={s.sample_id}>
                        <td className="mono">{s.sample_id}</td>
                        <td><span className="badge badge-muted">{s.verification_status}</span></td>
                        <td className="mono">{s.suspected_category || '—'}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{s.detection_method}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{s.label_provenance}</td>
                        <td>
                          {s.verification_status === 'UNLABELLED' && (
                            <div className="controls-row">
                              <button className="btn btn-sm" disabled={busy} onClick={() => runAction(() => api.verifyLearningSample(s.sample_id, { verification_status: 'VERIFIED_ATTACK', label: s.suspected_category || 'Attack', provenance: 'analyst_verified' }), `Verified ${s.sample_id} as attack`)}>Attack</button>
                              <button className="btn btn-sm" disabled={busy} onClick={() => runAction(() => api.verifyLearningSample(s.sample_id, { verification_status: 'VERIFIED_BENIGN', label: 'BENIGN', provenance: 'analyst_verified' }), `Verified ${s.sample_id} as benign`)}>Benign</button>
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {tab === 'events' && (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Persistent Security Event History (SQLite WAL)</div>
                <div className="card-sub">Retains classification state, verification status, correlation group, and model version</div>
              </div>
              <button className="btn btn-sm" disabled={busy} onClick={() => runAction(() => api.backupStorage(), 'Online SQLite backup created.')}>
                <Database size={13} /> Backup DB
              </button>
            </div>
            {(events?.events || []).length === 0 ? (
              <EmptyState title="No persisted security events yet" description="Events captured by live monitoring persist safely across restarts." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Time</th><th>State</th><th>Category</th><th>Severity</th><th>Method</th><th>Src → Dst</th><th>Verified</th></tr></thead>
                  <tbody>
                    {events.events.slice(0, 40).map((ev: any) => (
                      <tr key={ev.event_id}>
                        <td className="mono">{String(ev.timestamp).slice(11, 19)}</td>
                        <td><span className="badge badge-cyan">{ev.classification_state}</span></td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.category}</td>
                        <td><span className="badge badge-warn">{ev.severity}</span></td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.detection_method}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.source_ip} → {ev.destination_ip}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{ev.verification_status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          <div className="card">
            <div className="card-header"><div className="card-title">Privileged Operation Audit Logs ({audit?.auth_mode?.mode || 'local'})</div></div>
            {(audit?.logs || []).length === 0 ? (
              <EmptyState title="No audit events yet" description="Auth checks, verifications, training jobs, promotions, and rollbacks are logged here." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Resource</th><th>Status</th></tr></thead>
                  <tbody>
                    {audit.logs.slice(0, 25).map((l: any) => (
                      <tr key={l.audit_id}>
                        <td className="mono">{String(l.timestamp).slice(11, 19)}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{l.actor}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{l.action}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{l.resource}</td>
                        <td><span className="badge badge-muted">{l.status}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
