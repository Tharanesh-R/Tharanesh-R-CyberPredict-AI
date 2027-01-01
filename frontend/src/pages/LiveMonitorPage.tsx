import React, { useEffect, useMemo, useState } from 'react';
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
import { Eye, EyeOff, Play, Radio, RotateCcw, Search, ShieldAlert, Square } from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { fmtBytes, fmtNum, fmtRatio, fmtTime, fmtUptime, maskIp } from '../services/formatters';
import type { LiveAlert, NetworkInterface } from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { AiPredictionBadge } from '../components/StatusBadge';
import { ChartTooltip } from '../components/ChartTooltip';
import { AlertTable } from '../components/AlertTable';
import { AlertDetailDrawer } from '../components/AlertDetailDrawer';
import { EmptyState, NoticeBanner } from '../components/StateViews';

export const LiveMonitorPage: React.FC = () => {
  const { snapshot, setSnapshot, liveMitre, wsConnected } = useLiveData();
  const [ifaces, setIfaces] = useState<NetworkInterface[]>([]);
  const [selectedIface, setSelectedIface] = useState<string>('');
  const [rollingWin, setRollingWin] = useState<number>(60);
  const [maskIps, setMaskIps] = useState<boolean>(false);
  const [flowSearch, setFlowSearch] = useState<string>('');
  const [flowPredFilter, setFlowPredFilter] = useState<string>('ALL');
  const [selectedAlert, setSelectedAlert] = useState<LiveAlert | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    api
      .liveInterfaces()
      .then((res) => {
        const list = res.interfaces || [];
        setIfaces(list);
        setSelectedIface((prev) => {
          if (prev) return prev;
          const preferred =
            list.find((i) => i.name === 'wlan0' && i.is_up) ||
            list.find((i) => i.is_up && i.kind === 'wifi') ||
            list.find((i) => i.is_up && i.kind === 'ethernet') ||
            list.find((i) => i.is_up) ||
            list[0];
          return preferred?.name || '';
        });
      })
      .catch((e) => setErrorMsg(e?.message || 'Unable to list network interfaces'));
  }, []);

  useEffect(() => {
    if (snapshot?.interface && !selectedIface) {
      setSelectedIface(snapshot.interface);
    } else if (snapshot?.lab_config?.preferred_interface && !selectedIface) {
      setSelectedIface(snapshot.lab_config.preferred_interface);
    }
    if (snapshot?.rolling_window_s && !snapshot.running) {
      setRollingWin(snapshot.rolling_window_s);
    }
  }, [snapshot?.interface, snapshot?.lab_config?.preferred_interface, snapshot?.rolling_window_s, snapshot?.running, selectedIface]);

  const mitreByAlert = useMemo(() => {
    const map = new Map();
    for (const m of liveMitre?.mappings || []) {
      map.set(m.alert_id, m);
    }
    return map;
  }, [liveMitre]);

  const handleStart = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveStart(selectedIface, rollingWin);
      setSnapshot(st);
    } catch (e: any) {
      setErrorMsg(e?.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveStop();
      setSnapshot(st);
    } catch (e: any) {
      setErrorMsg(e?.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const st = await api.liveReset();
      setSnapshot(st);
      setSelectedAlert(null);
    } catch (e: any) {
      setErrorMsg(e?.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const running = Boolean(snapshot?.running);
  const obs = snapshot?.observed;
  const roll = snapshot?.suspicious_metrics?.rolling;
  const aiRoll = snapshot?.ai_classification?.rolling;
  const aiCum = snapshot?.ai_classification?.cumulative;
  const rules = snapshot?.rule_detection;
  const allAlerts = rules?.alerts || [];
  const ts = snapshot?.timeseries || [];
  const flows = snapshot?.recent_flows || [];
  const diag = rules?.diagnostics;
  const conn = obs?.connection_states;

  const filteredFlows = useMemo(() => {
    const q = flowSearch.trim().toLowerCase();
    return flows.filter((f) => {
      if (flowPredFilter !== 'ALL') {
        const pred = (f.ai_prediction || 'UNSUPPORTED').toUpperCase();
        if (flowPredFilter === 'RULE_FLAGGED' && !f.rule_suspicious) return false;
        if (flowPredFilter !== 'RULE_FLAGGED' && pred !== flowPredFilter) return false;
      }
      if (q) {
        const hay = `${f.src_ip} ${f.dst_ip} ${f.src_port} ${f.dst_port} ${f.protocol} ${f.stage || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [flows, flowSearch, flowPredFilter]);

  const selectedIfaceObj = ifaces.find((i) => i.name === selectedIface);
  const targetIpDisplay =
    snapshot?.target_ip ||
    selectedIfaceObj?.ipv4?.[0] ||
    snapshot?.lab_config?.target_ip ||
    'Auto on start';

  return (
    <div className="stack-16">
      {/* Capture Control Bar */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">
              <Radio
                size={15}
                style={{ color: running ? 'var(--status-ok)' : 'var(--text-muted)' }}
              />
              Packet Capture Controls
              <span className={running ? 'badge badge-ok' : 'badge badge-muted'}>
                {running ? `LIVE · ${snapshot?.interface}` : 'IDLE'}
              </span>
              <span className={wsConnected ? 'badge badge-cyan' : 'badge badge-warn'}>
                {wsConnected ? 'WebSocket 1s' : 'REST Polling'}
              </span>
            </div>
            <div className="card-sub">
              Target IP: <span className="mono">{targetIpDisplay}</span>
              {running && snapshot?.uptime_seconds ? ` · Uptime ${fmtUptime(snapshot.uptime_seconds)}` : ''}
              {' · '}TShark metadata only (no packet payloads stored)
            </div>
          </div>

          <div className="controls-row">
            <select
              className="select"
              value={selectedIface}
              disabled={running || ifaces.length === 0}
              onChange={(e) => setSelectedIface(e.target.value)}
              aria-label="Network interface"
            >
              {ifaces.length === 0 && <option value="">No interfaces</option>}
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
              {maskIps ? 'IPs Masked' : 'Mask IPs'}
            </button>
            {!running ? (
              <button
                className="btn btn-primary"
                disabled={busy || !selectedIface}
                onClick={handleStart}
              >
                <Play size={13} /> Start Capture
              </button>
            ) : (
              <button className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <Square size={13} /> Stop Capture
              </button>
            )}
            <button className="btn" disabled={busy} onClick={handleReset}>
              <RotateCcw size={13} /> Reset
            </button>
          </div>
        </div>

        {(errorMsg || snapshot?.last_error) && (
          <div style={{ marginTop: 12 }}>
            <NoticeBanner variant="error">{errorMsg || snapshot?.last_error}</NoticeBanner>
          </div>
        )}
      </div>

      {/* KPI Strip */}
      <div className="grid-4">
        <KpiCard
          label="Live Packets"
          value={fmtNum(obs?.total_packets || 0)}
          foot={`${fmtNum(obs?.packets_per_sec || 0)} pkt/s · Active flows: ${fmtNum(obs?.active_flows || 0)}`}
          tone="blue"
        />
        <KpiCard
          label="Bandwidth (Rx / Tx)"
          value={
            <>
              {Number(obs?.download_mbps || 0).toFixed(2)} / {Number(obs?.upload_mbps || 0).toFixed(2)}{' '}
              <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-muted)' }}>Mbps</span>
            </>
          }
          valueSize={20}
          foot={`Rx ${fmtBytes(obs?.total_rx_bytes || 0)} · Tx ${fmtBytes(obs?.total_tx_bytes || 0)}`}
          tone="blue"
        />
        <KpiCard
          label={`Rule Suspicious (${roll?.window_seconds || rollingWin}s)`}
          value={fmtNum(rules?.rolling_suspicious_flow_count || 0)}
          valueColor={(rules?.active_alert_count || 0) > 0 ? 'var(--status-crit)' : undefined}
          foot={`${fmtNum(rules?.active_alert_count || 0)} active alert(s) · Rate ${fmtRatio(roll?.suspicious_activity_rate_pct)}`}
          tone={(rules?.active_alert_count || 0) > 0 ? 'crit' : 'ok'}
        />
        <KpiCard
          label="AI Attack Ratio (CIC-IDS2017)"
          value={fmtRatio(aiRoll?.ai_attack_ratio_pct)}
          valueColor={(aiRoll?.ai_attack_flows || 0) > 0 ? 'var(--status-high)' : 'var(--accent-blue)'}
          foot={`Normal ${fmtNum(aiCum?.ai_normal_flows || 0)} · Attack ${fmtNum(aiCum?.ai_attack_flows || 0)} · Unavail ${fmtNum(aiCum?.ai_unavailable_flows || 0)}`}
          tone={(aiRoll?.ai_attack_flows || 0) > 0 ? 'high' : 'default'}
        />
      </div>

      {/* TCP Handshake States & Deduplication Diagnostics */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 10 }}>
          <div>
            <div className="card-title">TCP Connection State &amp; Rule Diagnostics</div>
            <div className="card-sub">
              Per-flow tracking prevents false positives from SYN retransmits and normal TCP RST teardowns
            </div>
          </div>
          {(rules?.configured_dns_servers || []).length > 0 && (
            <span className="badge badge-muted">
              DNS: {rules?.configured_dns_servers.join(', ')}
            </span>
          )}
        </div>
        <div className="grid-4" style={{ gap: 10 }}>
          <div className="kv-item">
            <div className="kv-label">Established (SYN+ACK)</div>
            <div className="kv-val mono" style={{ color: 'var(--status-ok)' }}>
              {fmtNum(conn?.established || 0)}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">Refused (SYN→RST)</div>
            <div className="kv-val mono" style={{ color: (conn?.refused || 0) > 0 ? 'var(--status-high)' : undefined }}>
              {fmtNum(conn?.refused || 0)}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">SYN Pending / Timeout</div>
            <div className="kv-val mono">
              {fmtNum(conn?.syn_pending || 0)}{' '}
              <span className="text-muted">/ {fmtNum(conn?.syn_timeout || 0)}</span>
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">Deduplicated / Ignored</div>
            <div className="kv-val mono" style={{ fontSize: 12 }}>
              Retrans {fmtNum(diag?.syn_retransmits_deduplicated || 0)} · Mid-RST{' '}
              {fmtNum(diag?.midstream_rst_ignored || 0)} · Dup {fmtNum(diag?.suppressed_duplicate_updates || 0)}
            </div>
          </div>
        </div>
      </div>

      {snapshot?.ood_warning && (
        <NoticeBanner variant="warn">
          <strong>AI Domain-Shift Notice:</strong> {fmtRatio(aiRoll?.ood_rate_pct)} of recent
          AI-scored flows differ significantly from CIC-IDS2017 training data. Rule-based alerts
          operate independently.
        </NoticeBanner>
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
          {ts.length === 0 ? (
            <EmptyState title="Waiting for packet stream" description="Bandwidth chart updates every second during capture." />
          ) : (
            <div style={{ width: '100%', height: 220 }}>
              <ResponsiveContainer>
                <AreaChart data={ts} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                  <XAxis dataKey="label" tick={{ fill: '#7c8ba4', fontSize: 10 }} minTickGap={25} />
                  <YAxis tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                  <Tooltip content={<ChartTooltip formatter={(v) => `${Number(v).toFixed(3)} Mbps`} />} />
                  <Legend />
                  <Area
                    type="monotone"
                    dataKey="download_mbps"
                    name="Incoming Mbps"
                    stroke="#38bdf8"
                    fill="rgba(56, 189, 248, 0.16)"
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="upload_mbps"
                    name="Outgoing Mbps"
                    stroke="#818cf8"
                    fill="rgba(129, 140, 248, 0.12)"
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Packet Rate (Packets / sec)</div>
              <div className="card-sub">Total headers/s vs incoming host headers/s</div>
            </div>
          </div>
          {ts.length === 0 ? (
            <EmptyState title="Waiting for packet stream" description="Packet rate updates every second during capture." />
          ) : (
            <div style={{ width: '100%', height: 220 }}>
              <ResponsiveContainer>
                <LineChart data={ts} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                  <XAxis dataKey="label" tick={{ fill: '#7c8ba4', fontSize: 10 }} minTickGap={25} />
                  <YAxis tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                  <Tooltip content={<ChartTooltip formatter={(v) => `${fmtNum(Number(v))} pkt/s`} />} />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="packets_per_sec"
                    name="Total pkt/s"
                    stroke="#38bdf8"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="incoming_packets_per_sec"
                    name="Incoming Host pkt/s"
                    stroke="#10b981"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Filterable Rule-Based Alerts */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert
                size={15}
                style={{ color: allAlerts.length > 0 ? 'var(--status-crit)' : 'var(--text-muted)' }}
              />
              Rule-Based Alerts
              <span className="badge badge-warn">RULE_BASED</span>
            </div>
            <div className="card-sub">
              Window: {rules?.config?.port_scan_window_s ?? 30}s · Port Scan ≥
              {rules?.config?.port_scan_min_ports ?? 5} ports · Repeated TCP ≥
              {rules?.config?.repeated_attempt_threshold ?? 10} (web/DNS ≥
              {rules?.config?.common_port_repeated_threshold ?? 25}; DNS/53 ≥
              {rules?.config?.configured_dns_tcp_threshold ?? 80}) · High Freq ≥
              {rules?.config?.high_freq_single_dst_threshold ?? 25} single-dst or ≥
              {rules?.config?.high_freq_conn_threshold ?? 25} across ≥
              {rules?.config?.high_freq_min_distinct_ports ?? 5} ports · Refused RST ≥
              {rules?.config?.failed_conn_rst_threshold ?? 5}
              {(rules?.configured_dns_servers || []).length > 0 && (
                <> · System DNS: <span className="mono">{rules?.configured_dns_servers?.join(', ')}</span></>
              )}
              {' '}· Active: {rules?.active_alert_count || 0} ·
              Resolved: {rules?.resolved_alert_count || 0} · Total: {rules?.cumulative_alert_count || 0}
            </div>
          </div>
        </div>
        <AlertTable
          alerts={allAlerts}
          mitreByAlert={mitreByAlert}
          maskIps={maskIps}
          selectedAlertId={selectedAlert?.alert_id}
          onSelectAlert={setSelectedAlert}
          maxRows={40}
        />
      </div>

      {/* Captured Flows Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              Captured Network Flows &amp; AI Results ({filteredFlows.length} / {flows.length})
            </div>
            <div className="card-sub">
              Unsupported flows (&lt;2 packets or ICMP) are marked AI Unavailable — never counted as Normal
            </div>
          </div>
          <div className="controls-row">
            <div className="input-icon-wrap" style={{ minWidth: 180 }}>
              <Search size={13} />
              <input
                className="input"
                placeholder="Filter IP, port, proto..."
                value={flowSearch}
                onChange={(e) => setFlowSearch(e.target.value)}
                aria-label="Filter captured flows"
              />
            </div>
            <select
              className="select"
              value={flowPredFilter}
              onChange={(e) => setFlowPredFilter(e.target.value)}
              aria-label="Filter flows by prediction"
            >
              <option value="ALL">All Flows</option>
              <option value="ATTACK">AI: Attack</option>
              <option value="NORMAL">AI: Normal</option>
              <option value="UNSUPPORTED">AI: Unavailable</option>
              <option value="RULE_FLAGGED">Rule Flagged</option>
            </select>
          </div>
        </div>

        {filteredFlows.length === 0 ? (
          <EmptyState
            title={flows.length === 0 ? 'No flows captured yet' : 'No flows match your filter'}
            description={
              flows.length === 0
                ? 'Click Start Capture above to begin live packet metadata capture.'
                : 'Try adjusting your flow search or prediction filter.'
            }
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source IP</th>
                  <th>Destination IP</th>
                  <th>Proto</th>
                  <th className="text-right">Ports (S→D)</th>
                  <th>Flags</th>
                  <th className="text-right">Pkts</th>
                  <th>AI Prediction</th>
                  <th className="text-right">Conf.</th>
                  <th>Rule Flag</th>
                </tr>
              </thead>
              <tbody>
                {filteredFlows.slice(0, 50).map((f) => {
                  const aiPred = f.ai_prediction || 'UNSUPPORTED';
                  return (
                    <tr
                      key={f.flow_id || `${f.timestamp}-${f.src_port}`}
                      className={f.rule_suspicious || aiPred === 'ATTACK' ? 'row-flagged' : undefined}
                    >
                      <td className="mono">{fmtTime(f.timestamp)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{maskIp(f.src_ip, maskIps)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{maskIp(f.dst_ip, maskIps)}</td>
                      <td className="mono">{f.protocol}</td>
                      <td className="text-right mono">{f.src_port}→{f.dst_port}</td>
                      <td className="mono text-muted" style={{ fontSize: 11 }}>{f.tcp_flags || '—'}</td>
                      <td className="text-right mono">{f.packets}</td>
                      <td>
                        <AiPredictionBadge prediction={aiPred} />
                      </td>
                      <td className="text-right mono">
                        {f.confidence !== null && f.confidence !== undefined
                          ? `${(f.confidence * 100).toFixed(1)}%`
                          : '—'}
                      </td>
                      <td>
                        {f.rule_suspicious ? (
                          <span className="badge badge-warn">
                            {(f.rule_categories || ['SUSPICIOUS'])[0]}
                          </span>
                        ) : (
                          <span className="text-muted" style={{ fontSize: 11 }}>—</span>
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

      <NoticeBanner variant="info">
        <strong>Packet Visibility Note:</strong>{' '}
        {snapshot?.wifi_visibility_note ||
          'On managed Wi-Fi networks, TShark sees traffic addressed to/from this host and broadcast/multicast frames — not unicast traffic between other clients.'}
      </NoticeBanner>

      <AlertDetailDrawer
        alert={selectedAlert}
        mitre={selectedAlert ? mitreByAlert.get(selectedAlert.alert_id) : null}
        maskIps={maskIps}
        onClose={() => setSelectedAlert(null)}
      />
    </div>
  );
};
