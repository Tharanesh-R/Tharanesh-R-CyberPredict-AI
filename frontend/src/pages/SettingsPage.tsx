import React, { useEffect, useState } from 'react';
import { api, fmtNum } from '../services/api';
import { DatasetManagementPage } from './DatasetManagementPage';

export const SettingsPage: React.FC = () => {
  const [tab, setTab] = useState<'config' | 'system' | 'datasets'>('config');
  const [ifaces, setIfaces] = useState<any[]>([]);
  const [labCfg, setLabCfg] = useState<any>({
    preferred_interface: 'wlan0',
    rolling_window_s: 60,
    target_ip: '',
    authorized_lab_ips: '',
  });
  const [rules, setRules] = useState<any>(null);
  const [anomaly, setAnomaly] = useState<any>(null);
  const [wifiNote, setWifiNote] = useState<string>('');
  const [cfgMsg, setCfgMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [ruleMsg, setRuleMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  const [health, setHealth] = useState<any>(null);
  const [trainInfo, setTrainInfo] = useState<any>(null);
  const [logs, setLogs] = useState<any[]>([]);

  const loadLogs = () => api.liveLogs(60).then((r) => setLogs(r.logs || [])).catch(() => null);

  useEffect(() => {
    api.liveInterfaces().then((r) => setIfaces(r.interfaces || [])).catch(() => null);
    api
      .liveConfig()
      .then((r) => {
        const c = r.config || {};
        setLabCfg({
          preferred_interface: c.preferred_interface || 'wlan0',
          rolling_window_s: c.rolling_window_s || 60,
          target_ip: c.target_ip || '',
          authorized_lab_ips: (c.authorized_lab_ips || []).join(', '),
        });
        setWifiNote(c.wifi_visibility_note || '');
        setAnomaly(r.anomaly_detection || null);
      })
      .catch(() => null);
    api.liveRules().then((r) => setRules(r.config || null)).catch(() => null);
    api.health().then(setHealth).catch(() => null);
    api.triggerTrainInfo('verify').then(setTrainInfo).catch(() => null);
    loadLogs();
  }, []);

  const saveLabConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setCfgMsg(null);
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
      setCfgMsg({ kind: 'err', text: err.message || String(err) });
    }
  };

  const saveRules = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rules) return;
    setRuleMsg(null);
    try {
      const numeric: Record<string, number> = {};
      Object.entries(rules).forEach(([k, v]) => {
        numeric[k] = Number(v);
      });
      const res = await api.updateLiveRules(numeric);
      setRules(res.config);
      setRuleMsg({ kind: 'ok', text: 'Detection thresholds updated.' });
    } catch (err: any) {
      setRuleMsg({ kind: 'err', text: err.message || String(err) });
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
                <div className="card-sub">Only private RFC1918 or loopback lab IPs are accepted — public/third-party IPs are rejected.</div>
              </div>
              <button type="submit" className="btn btn-primary">Save Configuration</button>
            </div>

            {cfgMsg && (
              <div className={cfgMsg.kind === 'ok' ? 'notice notice-ok' : 'notice notice-error'}>
                <div>{cfgMsg.text}</div>
              </div>
            )}

            <div className="grid-2">
              <div className="field-group">
                <label className="field-label">Preferred Network Interface</label>
                <select
                  className="select"
                  value={labCfg.preferred_interface}
                  onChange={(e) => setLabCfg({ ...labCfg, preferred_interface: e.target.value })}
                >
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
                  className="input"
                  type="number"
                  min={10}
                  max={600}
                  value={labCfg.rolling_window_s}
                  onChange={(e) => setLabCfg({ ...labCfg, rolling_window_s: e.target.value })}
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
                <span className="field-hint">Private/loopback only, e.g. 10.1.140.21 or 10.153.251.176</span>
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
              <div className="notice notice-info">
                <div><strong>Wi-Fi Visibility:</strong> {wifiNote}</div>
              </div>
            )}
          </form>

          {rules && (
            <form className="card stack-16" onSubmit={saveRules}>
              <div className="card-header" style={{ marginBottom: 0 }}>
                <div>
                  <div className="card-title">Rule-Based Detection Thresholds</div>
                  <div className="card-sub">Changes apply immediately without modifying trained ML models or feature schemas</div>
                </div>
                <button type="submit" className="btn btn-primary">Update Thresholds</button>
              </div>

              {ruleMsg && (
                <div className={ruleMsg.kind === 'ok' ? 'notice notice-ok' : 'notice notice-error'}>
                  <div>{ruleMsg.text}</div>
                </div>
              )}

              <div className="grid-3">
                {[
                  ['port_scan_min_ports', 'Port Scan Min Ports', 2, 500],
                  ['port_scan_window_s', 'Observation Window (s)', 5, 600],
                  ['min_conn_attempts', 'Min Connection Attempts', 2, 500],
                  ['repeated_attempt_threshold', 'Repeated TCP Threshold', 2, 1000],
                  ['common_port_repeated_threshold', 'Common Port (53/80/443) Thr', 5, 2000],
                  ['configured_dns_tcp_threshold', 'Configured DNS/53 Thr', 10, 5000],
                  ['high_freq_conn_threshold', 'High-Freq Multi-Port Thr', 5, 5000],
                  ['high_freq_single_dst_threshold', 'High-Freq Single-Dst Thr', 5, 5000],
                  ['failed_conn_rst_threshold', 'Refused RST Burst Thr', 2, 500],
                  ['syn_anomaly_min_attempts', 'Unanswered SYN Min Attempts', 3, 500],
                  ['abnormal_bytes_per_sec_threshold', 'Abnormal Throughput (B/s)', 100000, 5000000000],
                  ['alert_cooldown_s', 'Alert Deduplication Cooldown (s)', 1, 300],
                ].map(([key, label, min, max]) => (
                  <div className="field-group" key={String(key)}>
                    <label className="field-label">{label}</label>
                    <input
                      className="input mono"
                      type="number"
                      min={Number(min)}
                      max={Number(max)}
                      value={rules[String(key)] ?? ''}
                      onChange={(e) => setRules({ ...rules, [String(key)]: e.target.value })}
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
            <p style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
              {anomaly?.description ||
                'Architecture stub prepared for future Isolation Forest-based anomaly detection. Not yet trained, integrated, or active.'}
            </p>
          </div>
        </>
      )}

      {tab === 'system' && (
        <>
          {!health ? (
            <div className="state-box">Checking system health...</div>
          ) : (
            <>
              <div className="grid-4">
                <div className="card">
                  <div className="kpi-label">Offline Mode</div>
                  <div className="kpi-value" style={{ fontSize: 20, color: 'var(--status-ok)' }}>
                    {health.offline_ready ? 'READY' : 'CHECK'}
                  </div>
                  <div className="kpi-foot">No internet required</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Compute Device</div>
                  <div className="kpi-value" style={{ fontSize: 20 }}>{String(health.device).toUpperCase()}</div>
                  <div className="kpi-foot">PyTorch {health.torch}</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Host RAM</div>
                  <div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(health.memory_total_mb)} MiB</div>
                  <div className="kpi-foot">Available: {fmtNum(health.memory_available_mb)} MiB</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Python Runtime</div>
                  <div className="kpi-value" style={{ fontSize: 20 }}>{health.python}</div>
                  <div className="kpi-foot">XGB {health.xgboost || 'N/A'} · SHAP {health.shap || 'N/A'}</div>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-header"><div className="card-title">Saved Model Artifacts</div></div>
                  <div className="field-label" style={{ marginBottom: 6 }}>Temporal World Models (PyTorch)</div>
                  <ul className="mono" style={{ fontSize: 12, paddingLeft: 18, color: 'var(--accent-blue)' }}>
                    {(health.trained_temporal_checkpoints || []).map((c: string) => <li key={c}>{c}</li>)}
                  </ul>
                  <div className="field-label" style={{ margin: '12px 0 6px' }}>Flow Detection Models</div>
                  <ul className="mono" style={{ fontSize: 12, paddingLeft: 18, color: 'var(--text-secondary)' }}>
                    {(health.trained_detection_models || []).map((c: string) => <li key={c}>{c}</li>)}
                  </ul>
                </div>

                <div className="card">
                  <div className="card-header"><div className="card-title">Offline Retraining Commands</div></div>
                  <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: 10 }}>
                    {trainInfo?.message}
                  </p>
                  {trainInfo?.commands && (
                    <div className="stack-16" style={{ gap: 8 }}>
                      {Object.entries(trainInfo.commands).map(([k, cmd]: any) => (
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
                <div className="card-sub">Latest monitoring lifecycle, configuration, and rule alert events</div>
              </div>
              <button className="btn" onClick={loadLogs}>Refresh Logs</button>
            </div>
            {logs.length === 0 ? (
              <div className="state-box">No events logged yet in this session.</div>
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
                    {logs.map((l: any, idx: number) => (
                      <tr key={`${l.timestamp}-${idx}`}>
                        <td className="mono" style={{ fontSize: 11.5 }}>{String(l.timestamp).replace('T', ' ').slice(0, 19)}</td>
                        <td>
                          <span className={l.level === 'WARNING' || l.level === 'ERROR' ? 'badge badge-warn' : 'badge badge-muted'}>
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
