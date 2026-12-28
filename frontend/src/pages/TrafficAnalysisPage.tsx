import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  AreaChart,
  Area,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { api, fmtNum, fmtPct, shortTs } from '../services/api';

const DAYS = [
  { value: '', label: 'All Days (Mon–Fri)' },
  { value: '0', label: 'Monday — Benign Only' },
  { value: '1', label: 'Tuesday — FTP/SSH-Patator' },
  { value: '2', label: 'Wednesday — DoS / Heartbleed' },
  { value: '3', label: 'Thursday — Web Attacks / Infiltration' },
  { value: '4', label: 'Friday — Bot / PortScan → DDoS' },
];

const PROTO_COLORS: Record<string, string> = {
  TCP: '#2563eb',
  UDP: '#64748b',
  ICMP: '#d97706',
  OTHER: '#cbd5e1',
};

export const TrafficAnalysisPage: React.FC = () => {
  const [tab, setTab] = useState<'live' | 'history'>('live');
  const [live, setLive] = useState<any>(null);
  const [selectedFlow, setSelectedFlow] = useState<any>(null);

  const [day, setDay] = useState<string>('4');
  const [points, setPoints] = useState<any[]>([]);
  const [loadingHist, setLoadingHist] = useState(false);

  const loadLive = () => {
    api.liveStatus().then(setLive).catch(() => null);
  };

  useEffect(() => {
    loadLive();
    const id = window.setInterval(loadLive, 3000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (tab !== 'history') return;
    setLoadingHist(true);
    api
      .trafficTimeline({
        day_index: day === '' ? undefined : Number(day),
        downsample: day === '' ? 3 : 1,
      })
      .then((res) => setPoints(res.points || []))
      .finally(() => setLoadingHist(false));
  }, [tab, day]);

  const obs = live?.observed || {};
  const flows: any[] = live?.recent_flows || [];
  const protoData = Object.entries(obs.protocol_counts || {})
    .map(([name, val]) => ({ name, value: Number(val) }))
    .filter((x) => x.value > 0);

  const peakFlow = points.reduce((m, p) => Math.max(m, p.flow_count || 0), 0);
  const atkWins = points.filter((p) => p.is_attack_window === 1).length;
  const maxEnt = points.reduce((m, p) => Math.max(m, p.dst_port_entropy || 0), 0);

  return (
    <div className="stack-16">
      <div className="tabs">
        <button className={`tab-btn ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
          Live Flow Features
        </button>
        <button className={`tab-btn ${tab === 'history' ? 'active' : ''}`} onClick={() => setTab('history')}>
          Historical Dataset (CIC-IDS2017)
        </button>
      </div>

      {tab === 'live' ? (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="kpi-label">Total Packets</div>
              <div className="kpi-value">{fmtNum(obs.total_packets || 0)}</div>
              <div className="kpi-foot">DNS (port 53): {fmtNum(obs.dns_packets || 0)} pkts</div>
            </div>
            <div className="card">
              <div className="kpi-label">Unique Flows</div>
              <div className="kpi-value">{fmtNum(obs.total_unique_flows_seen || 0)}</div>
              <div className="kpi-foot">Active right now: {fmtNum(obs.active_flows || 0)}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Established TCP</div>
              <div className="kpi-value" style={{ color: 'var(--status-ok)' }}>
                {fmtNum(obs.connection_states?.established || 0)}
              </div>
              <div className="kpi-foot">Refused RST: {fmtNum(obs.connection_states?.refused || 0)} · Timeout: {fmtNum(obs.connection_states?.syn_timeout || 0)}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Extracted Schema</div>
              <div className="kpi-value">72<span style={{ fontSize: 15, color: 'var(--text-muted)', fontWeight: 500 }}>/78</span></div>
              <div className="kpi-foot">+6 verified zero-constant bulk cols</div>
            </div>
          </div>

          <div className="grid-3">
            <div className="card">
              <div className="card-header">
                <div className="card-title">Protocol Distribution</div>
              </div>
              {protoData.length === 0 ? (
                <div className="state-box" style={{ padding: 18 }}>No packets captured yet.</div>
              ) : (
                <div style={{ width: '100%', height: 210 }}>
                  <ResponsiveContainer>
                    <PieChart>
                      <Pie data={protoData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={68} label isAnimationActive={false}>
                        {protoData.map((entry) => (
                          <Cell key={entry.name} fill={PROTO_COLORS[entry.name] || '#cbd5e1'} />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">Top Source IPs</div>
              </div>
              {(obs.top_source_ips || []).length === 0 ? (
                <div className="state-box" style={{ padding: 18 }}>No source IPs recorded yet.</div>
              ) : (
                <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 7 }}>
                  {(obs.top_source_ips || []).slice(0, 7).map((item: any) => (
                    <div key={item.ip} style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border)', paddingBottom: 5 }}>
                      <span>{item.ip}</span>
                      <span style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>{fmtNum(item.packets)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">Top Destination Ports</div>
              </div>
              {(obs.top_destination_ports || []).length === 0 ? (
                <div className="state-box" style={{ padding: 18 }}>No destination ports recorded yet.</div>
              ) : (
                <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 7 }}>
                  {(obs.top_destination_ports || []).slice(0, 7).map((item: any) => (
                    <div key={item.port} style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border)', paddingBottom: 5 }}>
                      <span>
                        Port {item.port}
                        {item.port === 53 ? ' (DNS)' : item.port === 443 ? ' (HTTPS)' : item.port === 80 ? ' (HTTP)' : item.port === 8080 ? ' (Test HTTP)' : ''}
                      </span>
                      <span style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>{fmtNum(item.packets)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {selectedFlow && selectedFlow.supported_features && (
            <div className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">Supported Extracted Flow Features</div>
                  <div className="card-sub mono">
                    {selectedFlow.src_ip}:{selectedFlow.src_port} → {selectedFlow.dst_ip}:{selectedFlow.dst_port} ({selectedFlow.protocol})
                  </div>
                </div>
                <button className="btn" onClick={() => setSelectedFlow(null)}>Close</button>
              </div>
              <div className="grid-4" style={{ fontSize: 12.5 }}>
                <div><div className="field-label">Duration</div><div className="mono">{fmtNum(selectedFlow.supported_features.flow_duration_ms, 2)} ms</div></div>
                <div><div className="field-label">Fwd / Bwd Packets</div><div className="mono">{selectedFlow.supported_features.fwd_packets} / {selectedFlow.supported_features.bwd_packets}</div></div>
                <div><div className="field-label">Fwd / Bwd Bytes</div><div className="mono">{selectedFlow.supported_features.fwd_bytes} / {selectedFlow.supported_features.bwd_bytes}</div></div>
                <div><div className="field-label">Flow Bytes/s</div><div className="mono">{fmtNum(selectedFlow.supported_features.flow_bytes_per_s, 1)}</div></div>
                <div><div className="field-label">Flow Packets/s</div><div className="mono">{fmtNum(selectedFlow.supported_features.flow_packets_per_s, 1)}</div></div>
                <div><div className="field-label">Fwd Pkt Len Mean</div><div className="mono">{fmtNum(selectedFlow.supported_features.fwd_pkt_len_mean, 1)} B</div></div>
                <div><div className="field-label">Flags (SYN/ACK/RST/FIN)</div><div className="mono">{selectedFlow.supported_features.syn_flag_count}/{selectedFlow.supported_features.ack_flag_count}/{selectedFlow.supported_features.rst_flag_count}/{selectedFlow.supported_features.fin_flag_count}</div></div>
                <div><div className="field-label">Init Win Fwd</div><div className="mono">{selectedFlow.supported_features.init_win_bytes_fwd}</div></div>
              </div>
            </div>
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">Captured Flow Table</div>
                <div className="card-sub">Click &ldquo;Features&rdquo; on any flow to inspect real extracted CICFlowMeter-compatible features</div>
              </div>
            </div>
            {flows.length === 0 ? (
              <div className="state-box">No live flows captured yet. Start live monitoring to populate flow analytics.</div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Source IP</th>
                      <th>Destination IP</th>
                      <th>Protocol</th>
                      <th className="text-right">Src Port</th>
                      <th className="text-right">Dst Port</th>
                      <th className="text-right">Packets</th>
                      <th className="text-right">Bytes</th>
                      <th>Flags</th>
                      <th>Inspect</th>
                    </tr>
                  </thead>
                  <tbody>
                    {flows.slice(0, 40).map((f: any) => (
                      <tr key={f.flow_id}>
                        <td className="mono" style={{ fontSize: 11.5 }}>{f.src_ip}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{f.dst_ip}</td>
                        <td className="mono">{f.protocol}</td>
                        <td className="text-right mono">{f.src_port}</td>
                        <td className="text-right mono">{f.dst_port}</td>
                        <td className="text-right mono">{f.packets}</td>
                        <td className="text-right mono">{fmtNum(f.bytes)}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{f.tcp_flags || '—'}</td>
                        <td>
                          {f.supported_features ? (
                            <button className="btn" onClick={() => setSelectedFlow(f)}>Features</button>
                          ) : (
                            <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>—</span>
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
                <div className="card-sub">1-minute aggregated behavioral signals used for temporal forecasting</div>
              </div>
              <select className="select" value={day} onChange={(e) => setDay(e.target.value)}>
                {DAYS.map((d) => (
                  <option key={d.value} value={d.value}>{d.label}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid-4">
            <div className="card"><div className="kpi-label">Windows</div><div className="kpi-value">{fmtNum(points.length)}</div></div>
            <div className="card">
              <div className="kpi-label">Attack Windows</div>
              <div className="kpi-value" style={{ color: 'var(--status-crit)' }}>{fmtNum(atkWins)}</div>
              <div className="kpi-foot">{points.length ? fmtPct(atkWins / points.length) : '—'} of view</div>
            </div>
            <div className="card"><div className="kpi-label">Peak Flow Rate</div><div className="kpi-value">{fmtNum(peakFlow)}</div><div className="kpi-foot">flows / minute</div></div>
            <div className="card"><div className="kpi-label">Max Port Entropy</div><div className="kpi-value" style={{ color: 'var(--accent-blue)' }}>{maxEnt.toFixed(2)}</div><div className="kpi-foot">Shannon bits</div></div>
          </div>

          {loadingHist ? (
            <div className="state-box">Loading historical traffic series...</div>
          ) : (
            <div className="grid-2">
              <div className="card">
                <div className="card-header"><div className="card-title">Flow Volume &amp; Attack Ratio</div></div>
                <div style={{ width: '100%', height: 260 }}>
                  <ResponsiveContainer>
                    <AreaChart data={points}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="timestamp" tickFormatter={shortTs} tick={{ fill: '#64748b', fontSize: 10 }} minTickGap={35} />
                      <YAxis yAxisId="l" tick={{ fill: '#64748b', fontSize: 10 }} />
                      <YAxis yAxisId="r" orientation="right" domain={[0, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                      <Tooltip />
                      <Area yAxisId="l" type="monotone" dataKey="flow_count" name="Flows/min" stroke="#2563eb" fill="#dbeafe" />
                      <Area yAxisId="r" type="monotone" dataKey="attack_ratio" name="Attack Ratio" stroke="#dc2626" fill="#fee2e2" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card">
                <div className="card-header"><div className="card-title">Destination Port Entropy &amp; Unique Ports</div></div>
                <div style={{ width: '100%', height: 260 }}>
                  <ResponsiveContainer>
                    <LineChart data={points}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="timestamp" tickFormatter={shortTs} tick={{ fill: '#64748b', fontSize: 10 }} minTickGap={35} />
                      <YAxis yAxisId="l" tick={{ fill: '#64748b', fontSize: 10 }} />
                      <YAxis yAxisId="r" orientation="right" tick={{ fill: '#64748b', fontSize: 10 }} />
                      <Tooltip />
                      <Line yAxisId="l" type="monotone" dataKey="dst_port_entropy" name="Port Entropy (bits)" stroke="#2563eb" dot={false} strokeWidth={1.8} />
                      <Line yAxisId="r" type="monotone" dataKey="unique_dst_ports" name="Unique Dst Ports" stroke="#d97706" dot={false} strokeWidth={1.6} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
