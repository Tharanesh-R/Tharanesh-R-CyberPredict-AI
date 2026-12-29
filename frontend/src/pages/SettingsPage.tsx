import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { fmtDateTime, fmtNum } from '../services/formatters';
import type {
  AnomalyStatus,
  LiveLogEntry,
  NetworkInterface,
  RuleConfig,
  TrainInfoResponse,
} from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { EmptyState, NoticeBanner } from '../components/StateViews';
import { DatasetManagementPage } from './DatasetManagementPage';

/** All 16 fields matching backend/api/live_routes.py RuleConfigInput */
const RULE_FIELDS: Array<{
  key: keyof RuleConfig;
  label: string;
  min: number;
  max: number;
  step?: number;
}> = [
  { key: 'port_scan_min_ports', label: 'Port Scan Min Ports', min: 2, max: 500 },
  { key: 'port_scan_window_s', label: 'Observation Window (s)', min: 5, max: 600, step: 1 },
  { key: 'min_conn_attempts', label: 'Min Connection Attempts', min: 2, max: 500 },
  { key: 'repeated_attempt_threshold', label: 'Repeated TCP Threshold', min: 2, max: 1000 },
  { key: 'common_port_repeated_threshold', label: 'Common Port (53/80/443) Thr', min: 5, max: 2000 },
  { key: 'configured_dns_tcp_threshold', label: 'Configured DNS/53 Thr', min: 10, max: 5000 },
  { key: 'high_freq_conn_threshold', label: 'High-Freq Multi-Port Thr', min: 5, max: 5000 },
  { key: 'high_freq_single_dst_threshold', label: 'High-Freq Single-Dst Thr', min: 5, max: 5000 },
  { key: 'high_freq_common_dst_threshold', label: 'High-Freq Common-Dst Thr', min: 10, max: 5000 },
  { key: 'high_freq_min_distinct_ports', label: 'High-Freq Min Distinct Ports', min: 2, max: 500 },
  { key: 'failed_conn_rst_threshold', label: 'Refused RST Burst Thr', min: 2, max: 500 },
  { key: 'syn_timeout_s', label: 'SYN Timeout (s)', min: 1, max: 60, step: 0.5 },
  { key: 'syn_anomaly_min_attempts', label: 'Unanswered SYN Min Attempts', min: 3, max: 500 },
  { key: 'syn_anomaly_unanswered_ratio', label: 'Unanswered SYN Ratio (0.3–1.0)', min: 0.3, max: 1.0, step: 0.05 },
  { key: 'abnormal_bytes_per_sec_threshold', label: 'Abnormal Throughput (B/s)', min: 100000, max: 5000000000 },
  { key: 'alert_cooldown_s', label: 'Alert Deduplication Cooldown (s)', min: 1, max: 300, step: 1 },
];

export const SettingsPage: React.FC = () => {
  const { health } = useLiveData();
  const [tab, setTab] = useState<'config' | 'system' | 'datasets'>('config');
  const [ifaces, setIfaces] = useState<NetworkInterface[]>([]);
  const [labCfg, setLabCfg] = useState({
    preferred_interface: 'wlan0',
    rolling_window_s: 60,
    target_ip: '',
    authorized_lab_ips: '',
  });
  const [rules, setRules] = useState<RuleConfig | null>(null);
  const [anomaly, setAnomaly] = useState<AnomalyStatus | null>(null);
  const [wifiNote, setWifiNote] = useState<string>('');
  const [cfgMsg, setCfgMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [ruleMsg, setRuleMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [savingCfg, setSavingCfg] = useState(false);
  const [savingRules, setSavingRules] = useState(false);

  const [trainInfo, setTrainInfo] = useState<TrainInfoResponse | null>(null);
  const [logs, setLogs] = useState<LiveLogEntry[]>([]);

  const loadLogs = useCallback(
    () =>
      api
        .liveLogs(80)
        .then((r) => setLogs(r.logs || []))
        .catch(() => null),
    []
  );

  useEffect(() => {
    api.liveInterfaces().then((r) => setIfaces(r.interfaces || [])).catch(() => null);
    api
      .liveConfig()
      .then((r) => {
        const c = r.config || ({} as any);
        setLabCfg({
          preferred_interface: c.preferred_interface || 'wlan0',
          rolling_window_s: c.rolling_window_s || 60,
          target_ip: c.target_ip || '',
          authorized_lab_ips: (c.authorized_lab_ips || []).join(', '),
        });
        setWifiNote(c.wifi_visibility_note || '');
        setAnomaly((r.anomaly_detection as AnomalyStatus) || null);
      })
      .catch(() => null);
    api.liveRules().then((r) => setRules(r.config || null)).catch(() => null);
    api.triggerTrainInfo('verify').then(setTrainInfo).catch(() => null);
    loadLogs();
  }, [loadLogs]);

  const saveLabConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setCfgMsg(null);
    setSavingCfg(true);
    try {
      const ips = String(labCfg.authorized_lab_ips || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await api.updateLiveConfig({
        preferred_interface: labCfg.preferred_interface,
        rolling_window_s: Number(labCfg.rolling_window_s),
        target_ip: labCfg.target_ip.trim() || null,
        authorized_lab_ips: ips,
      });
      const c = res.config;
      setLabCfg({
        preferred_interface: c.preferred_interface,
        rolling_window_s: c.rolling_window_s,
        target_ip: c.target_ip || '',
        authorized_lab_ips: (c.authorized_lab_ips || []).join(', '),
      });
      setCfgMsg({ kind: 'ok', text: 'Safe lab configuration saved.' });
    } catch (err: any) {
      setCfgMsg({ kind: 'err', text: err?.message || String(err) });
    } finally {
      setSavingCfg(false);
    }
  };

  const saveRules = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rules) return;
    setRuleMsg(null);
    setSavingRules(true);
    try {
      const res = await api.updateLiveRules(rules);
      setRules(res.config);
      setRuleMsg({ kind: 'ok', text: 'All 16 detection thresholds updated.' });
    } catch (err: any) {
      setRuleMsg({ kind: 'err', text: err?.message || String(err) });
    } finally {
      setSavingRules(false);
    }
  };

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'config' ? 'active' : ''}`} onClick={() => setTab('config')}>
          Monitoring &amp; Thresholds
        </button>
        <button className={`tab-btn ${tab === 'system' ? 'active' : ''}`} onClick={() => setTab('system')}>
          System Health &amp; Logs
        </button>
        <button className={`tab-btn ${tab === 'datasets' ? 'active' : ''}`} onClick={() => setTab('datasets')}>
          Datasets
        </button>
      </div>

      {tab === 'config' && (
        <>
          <form className="card stack-16" onSubmit={saveLabConfig}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <div className="card-title">Network Interface &amp; Safe Lab Configuration</div>
                <div className="card-sub">
                  Only private RFC1918 or loopback lab IPs are accepted — public/third-party IPs are rejected.
                </div>
              </div>
              <button type="submit" className="btn btn-primary" disabled={savingCfg}>
                {savingCfg ? 'Saving...' : 'Save Configuration'}
              </button>
            </div>

            {cfgMsg && (
              <NoticeBanner variant={cfgMsg.kind === 'ok' ? 'ok' : 'error'}>
                {cfgMsg.text}
              </NoticeBanner>
            )}

            <div className="grid-2">
              <div className="field-group">
                <label className="field-label">Preferred Network Interface</label>
                <select
                  className="select"
                  value={labCfg.preferred_interface}
                  onChange={(e) => setLabCfg({ ...labCfg, preferred_interface: e.target.value })}
                >
                  {ifaces.length === 0 && <option value={labCfg.preferred_interface}>{labCfg.preferred_interface}</option>}
                  {ifaces.map((i) => (
                    <option key={i.name} value={i.name}>
                      {i.name} ({i.kind}, {i.state}{i.ipv4?.[0] ? ` · ${i.ipv4[0]}` : ''})
                    </option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Default Rolling Window (seconds)</label>
                <input
                  className="input mono"
                  type="number"
                  min={10}
                  max={600}
                  value={labCfg.rolling_window_s}
                  onChange={(e) => setLabCfg({ ...labCfg, rolling_window_s: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Target Kali IP (Optional Override)</label>
                <input
                  className="input mono"
                  placeholder="Auto-detected from interface"
                  value={labCfg.target_ip}
                  onChange={(e) => setLabCfg({ ...labCfg, target_ip: e.target.value })}
                />
                <span className="field-hint">Private/loopback only, e.g. 10.1.140.21</span>
              </div>
              <div className="field-group">
                <label className="field-label">Authorized Lab IPs (comma-separated)</label>
                <input
                  className="input mono"
                  value={labCfg.authorized_lab_ips}
                  onChange={(e) => setLabCfg({ ...labCfg, authorized_lab_ips: e.target.value })}
                />
                <span className="field-hint">Restricted to authorized private lab addresses</span>
              </div>
            </div>

            {wifiNote && (
              <NoticeBanner variant="info">
                <strong>Wi-Fi Visibility:</strong> {wifiNote}
              </NoticeBanner>
            )}
          </form>

          {rules && (
            <form className="card stack-16" onSubmit={saveRules}>
              <div className="card-header" style={{ marginBottom: 0 }}>
                <div>
                  <div className="card-title">Rule-Based Detection Thresholds (All 16 Parameters)</div>
                  <div className="card-sub">
                    Matches FastAPI <span className="mono">RuleConfigInput</span> schema; changes apply live without altering ML models
                  </div>
                </div>
                <button type="submit" className="btn btn-primary" disabled={savingRules}>
                  {savingRules ? 'Updating...' : 'Update Thresholds'}
                </button>
              </div>

              {ruleMsg && (
                <NoticeBanner variant={ruleMsg.kind === 'ok' ? 'ok' : 'error'}>
                  {ruleMsg.text}
                </NoticeBanner>
              )}

              <div className="grid-4">
                {RULE_FIELDS.map((field) => (
                  <div className="field-group" key={field.key}>
                    <label className="field-label">{field.label}</label>
                    <input
                      className="input mono"
                      type="number"
                      min={field.min}
                      max={field.max}
                      step={field.step ?? 1}
                      value={rules[field.key] ?? ''}
                      onChange={(e) =>
                        setRules({
                          ...rules,
                          [field.key]: Number(e.target.value),
                        })
                      }
                    />
                  </div>
                ))}
              </div>
            </form>
          )}

          <div className="card">
            <div className="card-header" style={{ marginBottom: 6 }}>
              <div className="card-title">Unknown Activity Detection (Future Roadmap)</div>
              <span className="badge badge-muted">{anomaly?.status || 'NOT_IMPLEMENTED'}</span>
            </div>
            <p className="text-secondary" style={{ fontSize: 12.5 }}>
              {anomaly?.description ||
                'Architecture stub prepared for future Isolation Forest-based anomaly detection. Not yet trained, integrated, or active.'}
            </p>
          </div>
        </>
      )}

      {tab === 'system' && (
        <>
          {!health ? (
            <NoticeBanner variant="error">
              Health endpoint unavailable. Verify that the FastAPI backend is running on port 8000.
            </NoticeBanner>
          ) : (
            <>
              <div className="grid-4">
                <KpiCard
                  label="Offline Mode"
                  value={health.offline_ready ? 'READY' : 'CHECK'}
                  valueSize={20}
                  valueColor="var(--status-ok)"
                  foot="No internet required"
                  tone="ok"
                />
                <KpiCard
                  label="Compute Device"
                  value={String(health.device).toUpperCase()}
                  valueSize={20}
                  foot={`PyTorch ${health.torch}`}
                  tone="blue"
                />
                <KpiCard
                  label="Host RAM"
                  value={health.memory_total_mb ? `${fmtNum(health.memory_total_mb)} MiB` : 'N/A'}
                  valueSize={20}
                  foot={
                    health.memory_available_mb
                      ? `Available: ${fmtNum(health.memory_available_mb)} MiB`
                      : 'Linux /proc/meminfo unavailable'
                  }
                />
                <KpiCard
                  label="Python Runtime"
                  value={health.python}
                  valueSize={20}
                  foot={`XGB ${health.xgboost || 'N/A'} · SHAP ${health.shap || 'N/A'}`}
                />
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-header">
                    <div className="card-title">Saved Model Artifacts</div>
                  </div>
                  <div className="field-label" style={{ marginBottom: 6 }}>
                    Temporal World Models (PyTorch)
                  </div>
                  <ul className="mono" style={{ fontSize: 12, paddingLeft: 18, color: 'var(--accent-blue)' }}>
                    {(health.trained_temporal_checkpoints || []).map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                  <div className="field-label" style={{ margin: '12px 0 6px' }}>
                    Flow Detection Models
                  </div>
                  <ul className="mono text-secondary" style={{ fontSize: 12, paddingLeft: 18 }}>
                    {(health.trained_detection_models || []).map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                </div>

                <div className="card">
                  <div className="card-header">
                    <div className="card-title">Offline Retraining Commands</div>
                  </div>
                  <p className="text-secondary" style={{ fontSize: 12.5, marginBottom: 10 }}>
                    {trainInfo?.message || 'Retraining commands unavailable.'}
                  </p>
                  {trainInfo?.commands && (
                    <div className="stack-12">
                      {Object.entries(trainInfo.commands).map(([k, cmd]) => (
                        <div key={k} className="code-block">
                          <div className="field-hint" style={{ marginBottom: 2 }}>{k}</div>
                          {cmd}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Event Logs</div>
                <div className="card-sub">
                  Latest monitoring lifecycle, configuration, and rule alert events
                </div>
              </div>
              <button className="btn btn-sm" onClick={loadLogs}>
                <RefreshCw size={12} /> Refresh Logs
              </button>
            </div>
            {logs.length === 0 ? (
              <EmptyState title="No events logged yet in this session" />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Level</th>
                      <th>Component</th>
                      <th>Message</th>
                    </tr>
                  </thead>
                  <tbody>
                    {logs.map((l, idx) => (
                      <tr key={`${l.timestamp}-${idx}`}>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {fmtDateTime(l.timestamp)}
                        </td>
                        <td>
                          <span
                            className={
                              l.level === 'ERROR'
                                ? 'badge badge-crit'
                                : l.level === 'WARNING'
                                  ? 'badge badge-warn'
                                  : 'badge badge-muted'
                            }
                          >
                            {l.level}
                          </span>
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{l.component}</td>
                        <td style={{ fontSize: 12 }}>{l.message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {tab === 'datasets' && <DatasetManagementPage />}
    </div>
  );
};
