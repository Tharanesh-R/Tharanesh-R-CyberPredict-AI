import React, { useEffect, useRef, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { AlertTriangle, Eye, EyeOff, Info, Play, Radio, RotateCcw, ShieldAlert, Square } from 'lucide-react';
import { api, fmtNum } from '../services/api';

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function maskIp(ip: string, enabled: boolean): string {
  if (!enabled || !ip) return ip;
  if (ip.includes(':')) {
    const parts = ip.split(':');
    return `${parts.slice(0, 2).join(':')}:•••`;
  }
  const parts = ip.split('.');
  if (parts.length === 4) return `${parts[0]}.${parts[1]}.•••.•••`;
  return ip;
}

function fmtRatio(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${v.toFixed(1)}%`;
}

function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleTimeString([], { hour12: false });
  } catch {
    return iso.slice(11, 19);
  }
}

function sevBadge(sev: string): string {
  switch ((sev || '').toUpperCase()) {
    case 'CRITICAL':
      return 'badge badge-crit';
    case 'HIGH':
      return 'badge badge-high';
    case 'MEDIUM':
      return 'badge badge-warn';
    default:
      return 'badge badge-muted';
  }
}

export const LiveMonitorPage: React.FC = () => {
  const [ifaces, setIfaces] = useState<any[]>([]);
  const [selectedIface, setSelectedIface] = useState<string>('');
  const [rollingWin, setRollingWin] = useState<number>(60);
  const [maskIps, setMaskIps] = useState<boolean>(false);
  const [alertFilter, setAlertFilter] = useState<'all' | 'active' | 'incoming'>('all');
  const [snap, setSnap] = useState<any>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    api
      .liveInterfaces()
      .then((res) => {
        const list = res.interfaces || [];
        setIfaces(list);
        const preferred =
          list.find((i: any) => i.name === 'wlan0' && i.is_up) ||
          list.find((i: any) => i.is_up && i.kind === 'wifi') ||
          list.find((i: any) => i.is_up && i.kind === 'ethernet') ||
          list.find((i: any) => i.is_up) ||
          list[0];
        if (preferred) setSelectedIface(preferred.name);
      })
      .catch((e) => setErrorMsg(String(e)));

    api
      .liveStatus()
      .then((st) => {
        setSnap(st);
        if (st?.interface) setSelectedIface(st.interface);
        else if (st?.lab_config?.preferred_interface) setSelectedIface(st.lab_config.preferred_interface);
        if (st?.rolling_window_s) setRollingWin(st.rolling_window_s);
      })
      .catch((e) => setErrorMsg(String(e)));
  }, []);

  useEffect(() => {
    let alive = true;
    let pollTimer: number | null = null;
    const connectWs = () => {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${window.location.host}/api/live/ws`);
      wsRef.current = ws;
      ws.onopen = () => alive && setWsConnected(true);
      ws.onmessage = (ev) => {
        if (!alive) return;
        try {
          setSnap(JSON.parse(ev.data));
        } catch {
          // ignore malformed frame
        }
      };
      ws.onerror = () => alive && setWsConnected(false);
      ws.onclose = () => {
        if (!alive) return;
        setWsConnected(false);
        pollTimer = window.setTimeout(connectWs, 2000);
      };
    };
    connectWs();
    return () => {
      alive = false;
      if (pollTimer !== null) window.clearTimeout(pollTimer);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  const handleStart = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveStart(selectedIface, rollingWin);
      setSnap(st);
    } catch (e: any) {
      setErrorMsg(e.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveStop();
      setSnap(st);
    } catch (e: any) {
      setErrorMsg(e.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveReset();
      setSnap(st);
    } catch (e: any) {
      setErrorMsg(e.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const running = Boolean(snap?.running);
  const obs = snap?.observed || {};
  const roll = snap?.suspicious_metrics?.rolling || {};
  const aiRoll = snap?.ai_classification?.rolling || {};
  const aiCum = snap?.ai_classification?.cumulative || {};
  const rules = snap?.rule_detection || {};
  const allAlerts: any[] = rules.alerts || [];
  const alerts = allAlerts.filter((a: any) => {
    if (alertFilter === 'active') return Boolean(a.active);
    if (alertFilter === 'incoming') return a.traffic_direction === 'INCOMING_TO_HOST';
    return true;
  });
  const ts = snap?.timeseries || [];
  const flows = snap?.recent_flows || [];
  const selectedIfaceObj = ifaces.find((i) => i.name === selectedIface);
  const targetIpDisplay = snap?.target_ip || selectedIfaceObj?.ipv4?.[0] || snap?.lab_config?.target_ip || '—';

  return (
    <div className="stack-16">
      {/* Control Bar */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <Radio size={15} style={{ color: running ? 'var(--status-ok)' : 'var(--text-muted)' }} />
              Packet Capture Controls
              <span className={running ? 'badge badge-ok' : 'badge badge-muted'}>
                {running ? `LIVE · ${snap?.interface}` : 'IDLE'}
              </span>
              <span className={wsConnected ? 'badge badge-cyan' : 'badge badge-warn'}>
                {wsConnected ? 'WebSocket Live' : 'Reconnecting'}
              </span>
            </div>
            <div className="card-sub">
              Target IP: <span className="mono">{targetIpDisplay}</span> · Metadata only via TShark (no packet payloads stored)
            </div>
          </div>

          <div className="controls-row">
            <select
              className="select"
              value={selectedIface}
              disabled={running}
              onChange={(e) => setSelectedIface(e.target.value)}
              aria-label="Network interface"
            >
              {ifaces.map((i) => (
                <option key={i.name} value={i.name}>
                  {i.name} ({i.state}{i.ipv4?.[0] ? ` · ${i.ipv4[0]}` : ''})
                </option>
              ))}
            </select>
            <select
              className="select"
              value={rollingWin}
              disabled={running}
              onChange={(e) => setRollingWin(Number(e.target.value))}
              aria-label="Rolling window"
            >
              <option value={30}>Window: 30s</option>
              <option value={60}>Window: 60s</option>
              <option value={120}>Window: 120s</option>
              <option value={300}>Window: 300s</option>
            </select>
            <button className="btn" onClick={() => setMaskIps((m) => !m)}>
              {maskIps ? <EyeOff size={13} /> : <Eye size={13} />}
              {maskIps ? 'Masked' : 'Mask IPs'}
            </button>
            {!running ? (
              <button className="btn btn-primary" disabled={busy || !selectedIface} onClick={handleStart}>
                <Play size={13} /> Start Monitoring
              </button>
            ) : (
              <button className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <Square size={13} /> Stop Monitoring
              </button>
            )}
            <button className="btn" disabled={busy} onClick={handleReset}>
              <RotateCcw size={13} /> Reset
            </button>
          </div>
        </div>
        {(errorMsg || snap?.last_error) && (
          <div className="notice notice-error" style={{ marginTop: 12 }}>
            <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{errorMsg || snap?.last_error}</div>
          </div>
        )}
      </div>

      {/* KPI Strip: Observed Traffic + Separated Detection Metrics */}
      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">Live Packets</div>
          <div className="kpi-value">{fmtNum(obs.total_packets || 0)}</div>
          <div className="kpi-foot">{fmtNum(obs.packets_per_sec || 0)} pkt/s · Active flows: {fmtNum(obs.active_flows || 0)}</div>
        </div>

        <div className="card">
          <div className="kpi-label">Incoming / Outgoing</div>
          <div className="kpi-value" style={{ fontSize: 20 }}>
            {Number(obs.download_mbps || 0).toFixed(2)} / {Number(obs.upload_mbps || 0).toFixed(2)} <span style={{ fontSize: 12, fontWeight: 500 }}>Mbps</span>
          </div>
          <div className="kpi-foot">Rx {fmtBytes(obs.total_rx_bytes || 0)} · Tx {fmtBytes(obs.total_tx_bytes || 0)}</div>
        </div>

        <div className="card">
          <div className="kpi-label">Rule-Based Suspicious ({roll.window_seconds || rollingWin}s)</div>
          <div className="kpi-value" style={{ color: (rules.active_alert_count || 0) > 0 ? 'var(--status-crit)' : 'var(--text-primary)' }}>
            {fmtNum(rules.rolling_suspicious_flow_count || 0)}
          </div>
          <div className="kpi-foot">
            {fmtNum(rules.active_alert_count || 0)} active alert(s) · Rate: {fmtRatio(roll.suspicious_activity_rate_pct)}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">AI Classification (CIC-IDS2017)</div>
          <div className="kpi-value" style={{ color: (aiRoll.ai_attack_flows || 0) > 0 ? 'var(--status-crit)' : 'var(--accent-blue)' }}>
            {fmtRatio(aiRoll.ai_attack_ratio_pct)}
          </div>
          <div className="kpi-foot">
            Normal {fmtNum(aiCum.ai_normal_flows || 0)} · Attack {fmtNum(aiCum.ai_attack_flows || 0)} · Unavail {fmtNum(aiCum.ai_unavailable_flows || 0)}
          </div>
        </div>
      </div>

      {/* OOD Warning */}
      {snap?.ood_warning && (
        <div className="notice">
          <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>AI Domain-Shift Notice:</strong> {fmtRatio(aiRoll.ood_rate_pct)} of recent AI-scored flows differ significantly from CIC-IDS2017 training data. Rule-based alerts operate independently.
          </div>
        </div>
      )}

      {/* Charts */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Bandwidth (Mbps)</div>
              <div className="card-sub">Incoming (Rx) vs outgoing (Tx) observed traffic</div>
            </div>
          </div>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer>
              <AreaChart data={ts}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fill: '#64748b', fontSize: 10 }} minTickGap={25} />
                <YAxis tick={{ fill: '#64748b', fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Area type="monotone" dataKey="download_mbps" name="Incoming Mbps" stroke="#2563eb" fill="#dbeafe" isAnimationActive={false} />
                <Area type="monotone" dataKey="upload_mbps" name="Outgoing Mbps" stroke="#64748b" fill="#f1f5f9" isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Packet Rate (Packets / sec)</div>
              <div className="card-sub">Captured packet headers per second</div>
            </div>
          </div>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer>
              <LineChart data={ts}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fill: '#64748b', fontSize: 10 }} minTickGap={25} />
                <YAxis tick={{ fill: '#64748b', fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="packets_per_sec" name="Packets/sec" stroke="#2563eb" strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Rule-Based Alerts */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <ShieldAlert size={15} style={{ color: alerts.length > 0 ? 'var(--status-crit)' : 'var(--text-muted)' }} />
              Rule-Based Alerts
              <span className="badge badge-warn">RULE_BASED</span>
            </div>
            <div className="card-sub">
              Window: {rules.config?.port_scan_window_s ?? 30}s ·
              Port Scan ≥{rules.config?.port_scan_min_ports ?? 5} ports ·
              Repeated TCP ≥{rules.config?.repeated_attempt_threshold ?? 10} (web/DNS ≥{rules.config?.common_port_repeated_threshold ?? 25}; DNS/53 ≥{rules.config?.configured_dns_tcp_threshold ?? 80}) ·
              High Freq ≥{rules.config?.high_freq_single_dst_threshold ?? 25} single-dst or ≥{rules.config?.high_freq_conn_threshold ?? 25} across ≥{rules.config?.high_freq_min_distinct_ports ?? 5} ports ·
              Refused RST ≥{rules.config?.failed_conn_rst_threshold ?? 5}
              {(rules.configured_dns_servers || []).length > 0 && (
                <> · System DNS: <span className="mono">{rules.configured_dns_servers.join(', ')}</span></>
              )}
              {' '}· Active: {rules.active_alert_count || 0} · Resolved: {rules.resolved_alert_count || 0} · Total: {rules.cumulative_alert_count || 0}
            </div>
          </div>
          <select
            className="select"
            value={alertFilter}
            onChange={(e) => setAlertFilter(e.target.value as 'all' | 'active' | 'incoming')}
          >
            <option value="all">All ({allAlerts.length})</option>
            <option value="active">Active ({rules.active_alert_count || 0})</option>
            <option value="incoming">Incoming Only</option>
          </select>
        </div>
        {alerts.length === 0 ? (
          <div className="state-box">No rule-based suspicious alerts matching this filter.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Alert</th>
                  <th>State</th>
                  <th>Severity</th>
                  <th>Category</th>
                  <th>Source → Destination</th>
                  <th className="text-right">Ports</th>
                  <th>Reason &amp; Evidence</th>
                </tr>
              </thead>
              <tbody>
                {alerts.slice(0, 20).map((a: any) => (
                  <tr key={a.alert_id} className={a.active ? 'row-flagged' : undefined}>
                    <td className="mono">
                      <div style={{ fontWeight: 600 }}>{a.alert_id}</div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{fmtTime(a.last_seen || a.timestamp)}</div>
                    </td>
                    <td>
                      <span className={a.active ? 'badge badge-crit' : a.lifecycle === 'RESOLVED' ? 'badge badge-ok' : 'badge badge-muted'}>
                        {a.lifecycle || (a.active ? 'ACTIVE' : 'HISTORICAL')}
                      </span>
                    </td>
                    <td><span className={sevBadge(a.severity)}>{a.severity}</span></td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{a.detection_category}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {maskIp(a.source_ip, maskIps)} → {maskIp(a.destination_ip, maskIps)}{a.destination_port ? `:${a.destination_port}` : ''}
                    </td>
                    <td className="text-right mono">{a.distinct_dst_ports}</td>
                    <td style={{ fontSize: 12, maxWidth: 400 }}>
                      <div>{a.detection_reason}</div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Live Traffic Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Captured Network Traffic &amp; AI Results ({flows.length} recent flows)</div>
            <div className="card-sub">Unsupported flows (&lt;2 packets or ICMP) are marked AI Unavailable and never counted as Normal</div>
          </div>
        </div>
        {flows.length === 0 ? (
          <div className="state-box">No flows captured yet. Click <strong>Start Monitoring</strong> above to begin live capture.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source IP</th>
                  <th>Destination IP</th>
                  <th>Protocol</th>
                  <th className="text-right">Ports (S→D)</th>
                  <th>Flags</th>
                  <th className="text-right">Pkts</th>
                  <th>AI Prediction</th>
                  <th className="text-right">Conf.</th>
                  <th>Rule Flag</th>
                </tr>
              </thead>
              <tbody>
                {flows.slice(0, 40).map((f: any) => {
                  const aiPred = f.ai_prediction || 'UNSUPPORTED';
                  return (
                    <tr key={f.flow_id || `${f.timestamp}-${f.src_port}`} className={f.rule_suspicious || aiPred === 'ATTACK' ? 'row-flagged' : undefined}>
                      <td className="mono">{fmtTime(f.timestamp)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{maskIp(f.src_ip, maskIps)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{maskIp(f.dst_ip, maskIps)}</td>
                      <td className="mono">{f.protocol}</td>
                      <td className="text-right mono">{f.src_port}→{f.dst_port}</td>
                      <td className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{f.tcp_flags || '—'}</td>
                      <td className="text-right mono">{f.packets}</td>
                      <td>
                        <span className={aiPred === 'ATTACK' ? 'badge badge-crit' : aiPred === 'NORMAL' ? 'badge badge-ok' : 'badge badge-muted'}>
                          {aiPred === 'UNSUPPORTED' ? 'AI Unavailable' : aiPred}
                        </span>
                      </td>
                      <td className="text-right mono">
                        {f.confidence !== null && f.confidence !== undefined ? `${(f.confidence * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td>
                        {f.rule_suspicious ? (
                          <span className="badge badge-warn">{(f.rule_categories || ['SUSPICIOUS'])[0]}</span>
                        ) : (
                          <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>—</span>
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

      {/* Wi-Fi Packet Visibility Limitation Notice */}
      <div className="notice notice-info">
        <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Packet Visibility Note:</strong> {snap?.wifi_visibility_note || 'On managed Wi-Fi networks, TShark sees traffic addressed to/from this host and broadcast/multicast frames — not unicast traffic between other clients.'}
        </div>
      </div>
    </div>
  );
};
