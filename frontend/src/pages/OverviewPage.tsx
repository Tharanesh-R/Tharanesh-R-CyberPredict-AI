import React, { useEffect, useRef, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { ArrowRight, Radio, ShieldAlert, TrendingUp } from 'lucide-react';
import { api, fmtNum } from '../services/api';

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

export const OverviewPage: React.FC<{ onNavigate: (page: string) => void }> = ({ onNavigate }) => {
  const [snap, setSnap] = useState<any>(null);
  const [wsOk, setWsOk] = useState<boolean>(false);
  const [err, setErr] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    api
      .liveStatus()
      .then(setSnap)
      .catch((e) => setErr(String(e)));

    let alive = true;
    let timer: number | null = null;
    const connect = () => {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${window.location.host}/api/live/ws`);
      wsRef.current = ws;
      ws.onopen = () => alive && setWsOk(true);
      ws.onmessage = (ev) => {
        if (!alive) return;
        try {
          setSnap(JSON.parse(ev.data));
        } catch {
          // ignore malformed frame
        }
      };
      ws.onerror = () => alive && setWsOk(false);
      ws.onclose = () => {
        if (!alive) return;
        setWsOk(false);
        timer = window.setTimeout(connect, 2500);
      };
    };
    connect();
    return () => {
      alive = false;
      if (timer !== null) window.clearTimeout(timer);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  if (err) return <div className="notice notice-error">Failed to reach CyberPredict AI API: {err}</div>;
  if (!snap) return <div className="state-box">Loading monitoring status...</div>;

  const running = Boolean(snap.running);
  const obs = snap.observed || {};
  const rules = snap.rule_detection || {};
  const aiCum = snap.ai_classification?.cumulative || {};
  const alerts: any[] = rules.alerts || [];
  const ts = snap.timeseries || [];

  return (
    <div className="stack-16">
      {/* Essential Status Strip */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <Radio size={15} style={{ color: running ? 'var(--status-ok)' : 'var(--text-muted)' }} />
              Monitoring Status: {running ? `Active on ${snap.interface}` : 'Idle'}
              <span className={running ? 'badge badge-ok' : 'badge badge-muted'}>
                {running ? 'LIVE' : 'IDLE'}
              </span>
              <span className={wsOk ? 'badge badge-cyan' : 'badge badge-muted'}>
                {wsOk ? 'Connected' : 'Reconnecting'}
              </span>
            </div>
            <div className="card-sub">
              Target IP: <span className="mono">{snap.target_ip || snap.lab_config?.target_ip || 'Auto on start'}</span>
              {' · '}Interface: <span className="mono">{snap.interface || snap.lab_config?.preferred_interface || 'wlan0'}</span>
              {' · '}Rule-based alerts and AI model predictions are tracked separately.
            </div>
          </div>
          <div className="controls-row">
            <button className="btn btn-primary" onClick={() => onNavigate('live')}>
              Open Live Monitoring <ArrowRight size={14} />
            </button>
          </div>
        </div>
      </div>

      {/* Essential 4 KPI Cards */}
      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">Total Packets</div>
          <div className="kpi-value">{fmtNum(obs.total_packets || 0)}</div>
          <div className="kpi-foot">{fmtNum(obs.packets_per_sec || 0)} pkt/s current rate</div>
        </div>

        <div className="card">
          <div className="kpi-label">Active Network Flows</div>
          <div className="kpi-value">{fmtNum(obs.active_flows || 0)}</div>
          <div className="kpi-foot">{fmtNum(obs.total_unique_flows_seen || 0)} unique seen</div>
        </div>

        <div className="card">
          <div className="kpi-label">Rule-Based Alerts</div>
          <div className="kpi-value" style={{ color: (rules.active_alert_count || 0) > 0 ? 'var(--status-crit)' : 'var(--text-primary)' }}>
            {fmtNum(rules.active_alert_count || 0)}
          </div>
          <div className="kpi-foot">{fmtNum(rules.cumulative_alert_count || 0)} total in session (RULE_BASED)</div>
        </div>

        <div className="card">
          <div className="kpi-label">AI Attack Predictions</div>
          <div className="kpi-value" style={{ color: (aiCum.ai_attack_flows || 0) > 0 ? 'var(--status-crit)' : 'var(--accent-blue)' }}>
            {fmtNum(aiCum.ai_attack_flows || 0)}
          </div>
          <div className="kpi-foot">
            of {fmtNum(aiCum.ai_classified_flows || 0)} AI-scored · {fmtNum(aiCum.ai_unavailable_flows || 0)} unavailable
          </div>
        </div>
      </div>

      {/* Current Network Activity Chart */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Current Network Activity</div>
            <div className="card-sub">Observed packets per second over the last 120 seconds (live packet headers only)</div>
          </div>
          <div className="controls-row">
            <button className="btn" onClick={() => onNavigate('traffic')}>Traffic Analysis</button>
            <button className="btn" onClick={() => onNavigate('forecast')}>
              <TrendingUp size={13} /> Forecasting
            </button>
          </div>
        </div>
        {ts.length === 0 ? (
          <div className="state-box">
            No live traffic captured yet. Go to <strong>Live Monitoring</strong>, select your network interface, and click <strong>Start Monitoring</strong>.
          </div>
        ) : (
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <AreaChart data={ts}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fill: '#64748b', fontSize: 11 }} minTickGap={28} />
                <YAxis tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="packets_per_sec"
                  name="Packets/sec"
                  stroke="#2563eb"
                  fill="#eff6ff"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Recent Security Alerts */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <ShieldAlert size={15} style={{ color: alerts.length > 0 ? 'var(--status-crit)' : 'var(--text-muted)' }} />
              Recent Security Alerts
            </div>
            <div className="card-sub">Rule-based suspicious activity alerts (not confirmed attacks or AI predictions)</div>
          </div>
          <button className="btn" onClick={() => onNavigate('detection')}>View All Detections</button>
        </div>
        {alerts.length === 0 ? (
          <div className="state-box">No suspicious activity alerts recorded in the current session.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Status</th>
                  <th>Severity</th>
                  <th>Category</th>
                  <th>Source → Destination</th>
                  <th>Summary</th>
                </tr>
              </thead>
              <tbody>
                {alerts.slice(0, 8).map((a: any) => (
                  <tr key={a.alert_id} className={a.active ? 'row-flagged' : undefined}>
                    <td className="mono">{fmtTime(a.last_seen || a.timestamp)}</td>
                    <td>
                      <span className={a.active ? 'badge badge-crit' : 'badge badge-muted'}>
                        {a.lifecycle || (a.active ? 'ACTIVE' : 'HISTORICAL')}
                      </span>
                    </td>
                    <td><span className={sevBadge(a.severity)}>{a.severity}</span></td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{a.detection_category}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {a.source_ip} → {a.destination_ip}{a.destination_port ? `:${a.destination_port}` : ''}
                    </td>
                    <td style={{ fontSize: 12, maxWidth: 360 }}>{a.detection_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
