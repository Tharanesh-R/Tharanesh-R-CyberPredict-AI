import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { Search } from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { fmtNum, fmtPct, portLabel, shortTs } from '../services/formatters';
import type { LiveFlowRecord, TrafficPoint } from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { ProtocolChart } from '../components/ProtocolChart';
import { ChartTooltip } from '../components/ChartTooltip';
import { EmptyState, ErrorState, LoadingState } from '../components/StateViews';

const DAYS = [
  { value: '', label: 'All Days (Mon–Fri)' },
  { value: '0', label: 'Monday — Benign Only' },
  { value: '1', label: 'Tuesday — FTP/SSH-Patator' },
  { value: '2', label: 'Wednesday — DoS / Heartbleed' },
  { value: '3', label: 'Thursday — Web Attacks / Infiltration' },
  { value: '4', label: 'Friday — Bot / PortScan → DDoS' },
];

export const TrafficAnalysisPage: React.FC = () => {
  const { snapshot: live } = useLiveData();
  const [tab, setTab] = useState<'live' | 'history'>('live');
  const [selectedFlow, setSelectedFlow] = useState<LiveFlowRecord | null>(null);

  const [day, setDay] = useState<string>('4');
  const [points, setPoints] = useState<TrafficPoint[]>([]);
  const [histErr, setHistErr] = useState<string | null>(null);
  const [loadingHist, setLoadingHist] = useState(false);
  const [histSearch, setHistSearch] = useState('');
  const [onlyAttackWin, setOnlyAttackWin] = useState(false);

  const loadHistory = useCallback(() => {
    setLoadingHist(true);
    setHistErr(null);
    api
      .trafficTimeline({
        day_index: day === '' ? undefined : Number(day),
        downsample: day === '' ? 3 : 1,
      })
      .then((res) => setPoints(res.points || []))
      .catch((e) => setHistErr(e?.message || 'Failed to load historical traffic timeline'))
      .finally(() => setLoadingHist(false));
  }, [day]);

  useEffect(() => {
    if (tab !== 'history') return;
    loadHistory();
  }, [tab, loadHistory]);

  const obs = live?.observed;
  const flows = live?.recent_flows || [];

  const peakFlow = useMemo(
    () => points.reduce((m, p) => Math.max(m, p.flow_count || 0), 0),
    [points]
  );
  const atkWins = useMemo(
    () => points.filter((p) => p.is_attack_window === 1).length,
    [points]
  );
  const maxEnt = useMemo(
    () => points.reduce((m, p) => Math.max(m, p.dst_port_entropy || 0), 0),
    [points]
  );

  const filteredHistRows = useMemo(() => {
    const q = histSearch.trim().toLowerCase();
    return points.filter((p) => {
      if (onlyAttackWin && p.is_attack_window !== 1) return false;
      if (q) {
        const hay = `${p.timestamp} ${p.session_name} ${p.active_stage} ${p.dominant_label}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [points, histSearch, onlyAttackWin]);

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
          Live Flow Features
        </button>
        <button className={`tab-btn ${tab === 'history' ? 'active' : ''}`} onClick={() => setTab('history')}>
          Historical Activity (CIC-IDS2017)
        </button>
      </div>

      {tab === 'live' ? (
        <>
          <div className="grid-4">
            <KpiCard
              label="Total Packets"
              value={fmtNum(obs?.total_packets || 0)}
              foot={`DNS (port 53): ${fmtNum(obs?.dns_packets || 0)} pkts`}
              tone="blue"
            />
            <KpiCard
              label="Unique Flows"
              value={fmtNum(obs?.total_unique_flows_seen || 0)}
              foot={`Active right now: ${fmtNum(obs?.active_flows || 0)}`}
              tone="blue"
            />
            <KpiCard
              label="Established TCP"
              value={fmtNum(obs?.connection_states?.established || 0)}
              valueColor="var(--status-ok)"
              foot={`Refused RST: ${fmtNum(obs?.connection_states?.refused || 0)} · Timeout: ${fmtNum(obs?.connection_states?.syn_timeout || 0)}`}
              tone="ok"
            />
            <KpiCard
              label="Feature Schema"
              value={
                <>
                  72<span style={{ fontSize: 14, color: 'var(--text-muted)', fontWeight: 500 }}>/78</span>
                </>
              }
              foot="+6 verified zero-constant bulk columns"
            />
          </div>

          <div className="grid-3">
            <div className="card">
              <div className="card-header">
                <div className="card-title">Protocol Distribution</div>
              </div>
              <ProtocolChart protocolCounts={obs?.protocol_counts} height={190} />
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">Top Source IPs</div>
              </div>
              {(obs?.top_source_ips || []).length === 0 ? (
                <EmptyState title="No source IPs yet" description="Start live monitoring to populate top talkers." />
              ) : (
                <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 7 }}>
                  {(obs?.top_source_ips || []).slice(0, 8).map((item) => (
                    <div
                      key={item.ip}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        borderBottom: '1px solid var(--border)',
                        paddingBottom: 5,
                      }}
                    >
                      <span>{item.ip}</span>
                      <span style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>
                        {fmtNum(item.packets)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">Top Destination Ports</div>
              </div>
              {(obs?.top_destination_ports || []).length === 0 ? (
                <EmptyState title="No destination ports yet" description="Captured service ports will appear here." />
              ) : (
                <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 7 }}>
                  {(obs?.top_destination_ports || []).slice(0, 8).map((item) => (
                    <div
                      key={item.port}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        borderBottom: '1px solid var(--border)',
                        paddingBottom: 5,
                      }}
                    >
                      <span>Port {portLabel(item.port)}</span>
                      <span style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>
                        {fmtNum(item.packets)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {selectedFlow && selectedFlow.supported_features && (
            <div className="card card-accent">
              <div className="card-header">
                <div>
                  <div className="card-title">Extracted Flow Feature Vector</div>
                  <div className="card-sub mono">
                    {selectedFlow.src_ip}:{selectedFlow.src_port} → {selectedFlow.dst_ip}:
                    {selectedFlow.dst_port} ({selectedFlow.protocol})
                  </div>
                </div>
                <button className="btn btn-sm" onClick={() => setSelectedFlow(null)}>
                  Close
                </button>
              </div>
              <div className="grid-4" style={{ gap: 10 }}>
                <div className="kv-item">
                  <div className="kv-label">Duration</div>
                  <div className="kv-val mono">{fmtNum(selectedFlow.supported_features.flow_duration_ms, 2)} ms</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Fwd / Bwd Packets</div>
                  <div className="kv-val mono">
                    {selectedFlow.supported_features.fwd_packets} / {selectedFlow.supported_features.bwd_packets}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Fwd / Bwd Bytes</div>
                  <div className="kv-val mono">
                    {fmtNum(selectedFlow.supported_features.fwd_bytes)} / {fmtNum(selectedFlow.supported_features.bwd_bytes)}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Flow Bytes / s</div>
                  <div className="kv-val mono">{fmtNum(selectedFlow.supported_features.flow_bytes_per_s, 1)}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Flow Packets / s</div>
                  <div className="kv-val mono">{fmtNum(selectedFlow.supported_features.flow_packets_per_s, 1)}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Fwd Pkt Len Mean</div>
                  <div className="kv-val mono">{fmtNum(selectedFlow.supported_features.fwd_pkt_len_mean, 1)} B</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">SYN / ACK / RST / FIN</div>
                  <div className="kv-val mono">
                    {selectedFlow.supported_features.syn_flag_count}/
                    {selectedFlow.supported_features.ack_flag_count}/
                    {selectedFlow.supported_features.rst_flag_count}/
                    {selectedFlow.supported_features.fin_flag_count}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Init Win Fwd</div>
                  <div className="kv-val mono">{fmtNum(selectedFlow.supported_features.init_win_bytes_fwd)}</div>
                </div>
              </div>
            </div>
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Captured Flow Table ({flows.length} recent)</div>
                <div className="card-sub">
                  Click &ldquo;Features&rdquo; on any flow to inspect extracted CICFlowMeter-compatible features
                </div>
              </div>
            </div>
            {flows.length === 0 ? (
              <EmptyState
                title="No live flows captured yet"
                description="Start live monitoring to populate flow analytics."
              />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Source IP</th>
                      <th>Destination IP</th>
                      <th>Proto</th>
                      <th className="text-right">Src Port</th>
                      <th className="text-right">Dst Port</th>
                      <th className="text-right">Packets</th>
                      <th className="text-right">Bytes</th>
                      <th>Flags</th>
                      <th>Inspect</th>
                    </tr>
                  </thead>
                  <tbody>
                    {flows.slice(0, 50).map((f) => (
                      <tr
                        key={f.flow_id}
                        className={selectedFlow?.flow_id === f.flow_id ? 'row-selected' : undefined}
                      >
                        <td className="mono" style={{ fontSize: 11.5 }}>{f.src_ip}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{f.dst_ip}</td>
                        <td className="mono">{f.protocol}</td>
                        <td className="text-right mono">{f.src_port}</td>
                        <td className="text-right mono">{f.dst_port}</td>
                        <td className="text-right mono">{f.packets}</td>
                        <td className="text-right mono">{fmtNum(f.bytes)}</td>
                        <td className="mono text-muted" style={{ fontSize: 11 }}>{f.tcp_flags || '—'}</td>
                        <td>
                          {f.supported_features ? (
                            <button className="btn btn-sm" onClick={() => setSelectedFlow(f)}>
                              Features
                            </button>
                          ) : (
                            <span className="text-muted" style={{ fontSize: 11 }}>—</span>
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
      ) : (
        <>
          <div className="card">
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <div className="card-title">Historical CIC-IDS2017 Traffic Explorer</div>
                <div className="card-sub">
                  1-minute aggregated behavioral signals used for temporal forecasting
                </div>
              </div>
              <select
                className="select"
                value={day}
                onChange={(e) => setDay(e.target.value)}
                aria-label="Select historical day"
              >
                {DAYS.map((d) => (
                  <option key={d.value} value={d.value}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid-4">
            <KpiCard label="Time Windows" value={fmtNum(points.length)} tone="blue" />
            <KpiCard
              label="Attack Windows"
              value={fmtNum(atkWins)}
              valueColor="var(--status-crit)"
              foot={points.length ? `${fmtPct(atkWins / points.length)} of selected day` : '—'}
              tone={atkWins > 0 ? 'crit' : 'ok'}
            />
            <KpiCard label="Peak Flow Rate" value={fmtNum(peakFlow)} foot="flows / minute" tone="blue" />
            <KpiCard
              label="Max Port Entropy"
              value={maxEnt.toFixed(2)}
              valueColor="var(--accent-blue)"
              foot="Shannon bits"
              tone="warn"
            />
          </div>

          {histErr ? (
            <ErrorState
              title="Historical timeline unavailable"
              message={histErr}
              onRetry={loadHistory}
            />
          ) : loadingHist ? (
            <LoadingState message="Loading historical traffic windows from CIC-IDS2017..." />
          ) : points.length === 0 ? (
            <EmptyState title="No historical traffic windows returned" />
          ) : (
            <>
              <div className="grid-2">
                <div className="card">
                  <div className="card-header">
                    <div className="card-title">Flow Volume &amp; Attack Ratio</div>
                  </div>
                  <div style={{ width: '100%', height: 265 }}>
                    <ResponsiveContainer>
                      <AreaChart data={points} margin={{ top: 6, right: 6, left: -12, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                        <XAxis
                          dataKey="timestamp"
                          tickFormatter={shortTs}
                          tick={{ fill: '#7c8ba4', fontSize: 10 }}
                          minTickGap={35}
                        />
                        <YAxis yAxisId="l" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                        <YAxis yAxisId="r" orientation="right" domain={[0, 1]} tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                        <Tooltip content={<ChartTooltip />} />
                        <Legend />
                        <Area
                          yAxisId="l"
                          type="monotone"
                          dataKey="flow_count"
                          name="Flows/min"
                          stroke="#38bdf8"
                          fill="rgba(56, 189, 248, 0.14)"
                          isAnimationActive={false}
                        />
                        <Area
                          yAxisId="r"
                          type="monotone"
                          dataKey="attack_ratio"
                          name="Attack Ratio"
                          stroke="#ef4444"
                          fill="rgba(239, 68, 68, 0.16)"
                          isAnimationActive={false}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <div className="card-title">Destination Port Entropy &amp; Unique Ports</div>
                  </div>
                  <div style={{ width: '100%', height: 265 }}>
                    <ResponsiveContainer>
                      <LineChart data={points} margin={{ top: 6, right: 6, left: -12, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                        <XAxis
                          dataKey="timestamp"
                          tickFormatter={shortTs}
                          tick={{ fill: '#7c8ba4', fontSize: 10 }}
                          minTickGap={35}
                        />
                        <YAxis yAxisId="l" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                        <YAxis yAxisId="r" orientation="right" tick={{ fill: '#7c8ba4', fontSize: 10 }} />
                        <Tooltip content={<ChartTooltip />} />
                        <Legend />
                        <Line
                          yAxisId="l"
                          type="monotone"
                          dataKey="dst_port_entropy"
                          name="Port Entropy (bits)"
                          stroke="#38bdf8"
                          dot={false}
                          strokeWidth={1.8}
                          isAnimationActive={false}
                        />
                        <Line
                          yAxisId="r"
                          type="monotone"
                          dataKey="unique_dst_ports"
                          name="Unique Dst Ports"
                          stroke="#f59e0b"
                          dot={false}
                          strokeWidth={1.6}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-header">
                  <div>
                    <div className="card-title">
                      Historical Activity Windows ({filteredHistRows.length} / {points.length})
                    </div>
                    <div className="card-sub">Searchable 1-minute behavioral snapshots with SYN/RST ratios</div>
                  </div>
                  <div className="controls-row">
                    <div className="input-icon-wrap" style={{ minWidth: 190 }}>
                      <Search size={13} />
                      <input
                        className="input"
                        placeholder="Search stage, label, session..."
                        value={histSearch}
                        onChange={(e) => setHistSearch(e.target.value)}
                      />
                    </div>
                    <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={onlyAttackWin}
                        onChange={(e) => setOnlyAttackWin(e.target.checked)}
                      />
                      Attack Windows Only
                    </label>
                  </div>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Timestamp</th>
                        <th>Session</th>
                        <th>Stage</th>
                        <th>Dominant Label</th>
                        <th className="text-right">Flows</th>
                        <th className="text-right">Atk Ratio</th>
                        <th className="text-right">Ports</th>
                        <th className="text-right">Entropy</th>
                        <th className="text-right">SYN / RST</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredHistRows.slice(0, 60).map((p) => (
                        <tr key={p.window_index} className={p.is_attack_window ? 'row-flagged' : undefined}>
                          <td className="mono">{shortTs(p.timestamp)}</td>
                          <td style={{ fontSize: 11.5 }}>{p.session_name}</td>
                          <td>
                            <span className={p.is_attack_window ? 'badge badge-crit' : 'badge badge-ok'}>
                              {p.active_stage}
                            </span>
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{p.dominant_label}</td>
                          <td className="text-right mono">{fmtNum(p.flow_count)}</td>
                          <td className="text-right mono">{fmtPct(p.attack_ratio)}</td>
                          <td className="text-right mono">{fmtNum(p.unique_dst_ports)}</td>
                          <td className="text-right mono">{p.dst_port_entropy.toFixed(2)}</td>
                          <td className="text-right mono" style={{ fontSize: 11.5 }}>
                            {fmtPct(p.syn_rate, 0)} / {fmtPct(p.rst_rate, 0)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {filteredHistRows.length > 60 && (
                  <div className="field-hint" style={{ marginTop: 8 }}>
                    Showing first 60 of {filteredHistRows.length} matching historical windows.
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
};
