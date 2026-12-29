import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Grid2x2,
  Network,
  Radio,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { fmtNum, fmtPct, fmtRatio, fmtUptime, shortTs } from '../services/formatters';
import type { LiveAlert, OverviewResponse } from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { RiskBadge } from '../components/StatusBadge';
import { ChartTooltip } from '../components/ChartTooltip';
import { AlertTable } from '../components/AlertTable';
import { AlertDetailDrawer } from '../components/AlertDetailDrawer';
import { SeverityChart } from '../components/SeverityChart';
import { ProtocolChart } from '../components/ProtocolChart';
import { EmptyState, LoadingState, NoticeBanner } from '../components/StateViews';

export const OverviewPage: React.FC<{ onNavigate: (page: string) => void }> = ({ onNavigate }) => {
  const { snapshot, liveMitre, health, apiState, wsConnected } = useLiveData();
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [overviewErr, setOverviewErr] = useState<string | null>(null);
  const [selectedAlert, setSelectedAlert] = useState<LiveAlert | null>(null);

  const loadOverview = useCallback(() => {
    setOverviewErr(null);
    api
      .overview()
      .then(setOverview)
      .catch((e) => setOverviewErr(e?.message || 'Overview endpoint unavailable'));
  }, []);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  const mitreByAlert = useMemo(() => {
    const map = new Map();
    for (const m of liveMitre?.mappings || []) {
      map.set(m.alert_id, m);
    }
    return map;
  }, [liveMitre]);

  if (!snapshot && apiState === 'connecting') {
    return <LoadingState message="Connecting to CyberPredict AI monitoring stream..." />;
  }

  const running = Boolean(snapshot?.running);
  const obs = snapshot?.observed;
  const rules = snapshot?.rule_detection;
  const aiCum = snapshot?.ai_classification?.cumulative;
  const aiRoll = snapshot?.ai_classification?.rolling;
  const alerts = rules?.alerts || [];
  const ts = snapshot?.timeseries || [];
  const preview = overview?.live_forecast_preview;

  return (
    <div className="stack-16">
      {/* Operational Status Banner */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">
              <Radio
                size={15}
                style={{ color: running ? 'var(--status-ok)' : 'var(--text-muted)' }}
              />
              Live Sensor Status: {running ? `Active on ${snapshot?.interface}` : 'Idle'}
              <span className={running ? 'badge badge-ok' : 'badge badge-muted'}>
                {running ? 'CAPTURING' : 'IDLE'}
              </span>
              <span
                className={
                  wsConnected
                    ? 'badge badge-cyan'
                    : apiState === 'offline'
                      ? 'badge badge-crit'
                      : 'badge badge-warn'
                }
              >
                {wsConnected ? 'WS LIVE' : apiState === 'offline' ? 'API OFFLINE' : 'REST POLL'}
              </span>
            </div>
            <div className="card-sub">
              Target IP:{' '}
              <span className="mono">
                {snapshot?.target_ip || snapshot?.lab_config?.target_ip || 'Auto on start'}
              </span>
              {' · '}Interface:{' '}
              <span className="mono">
                {snapshot?.interface || snapshot?.lab_config?.preferred_interface || '—'}
              </span>
              {running && snapshot?.uptime_seconds ? ` · Uptime: ${fmtUptime(snapshot.uptime_seconds)}` : ''}
              {' · '}Rule-based alerts and AI predictions are strictly separated.
            </div>
          </div>

          <div className="controls-row">
            <button className="btn" onClick={() => onNavigate('mitre')}>
              <Grid2x2 size={13} /> MITRE Matrix
            </button>
            <button className="btn" onClick={() => onNavigate('explainability')}>
              <BrainCircuit size={13} /> SHAP XAI
            </button>
            <button className="btn btn-primary" onClick={() => onNavigate('live')}>
              Live Monitoring <ArrowRight size={13} />
            </button>
          </div>
        </div>
      </div>

      {/* Primary SOC KPIs */}
      <div className="grid-4">
        <KpiCard
          label="Observed Packets"
          value={fmtNum(obs?.total_packets || 0)}
          foot={`${fmtNum(obs?.packets_per_sec || 0)} pkt/s · Rx ${Number(obs?.download_mbps || 0).toFixed(2)} / Tx ${Number(obs?.upload_mbps || 0).toFixed(2)} Mbps`}
          tone="blue"
          icon={<Activity size={15} />}
        />
        <KpiCard
          label="Active Network Flows"
          value={fmtNum(obs?.active_flows || 0)}
          foot={`${fmtNum(obs?.total_unique_flows_seen || 0)} unique flows · DNS: ${fmtNum(obs?.dns_packets || 0)} pkts`}
          tone="blue"
          icon={<Network size={15} />}
        />
        <KpiCard
          label="Rule-Based Alerts"
          value={fmtNum(rules?.active_alert_count || 0)}
          valueColor={(rules?.active_alert_count || 0) > 0 ? 'var(--status-crit)' : undefined}
          foot={`${fmtNum(rules?.resolved_alert_count || 0)} resolved · ${fmtNum(rules?.cumulative_alert_count || 0)} session total`}
          tone={(rules?.active_alert_count || 0) > 0 ? 'crit' : 'ok'}
          icon={<ShieldAlert size={15} />}
        />
        <KpiCard
          label="AI Attack Predictions"
          value={fmtNum(aiCum?.ai_attack_flows || 0)}
          valueColor={(aiCum?.ai_attack_flows || 0) > 0 ? 'var(--status-high)' : 'var(--accent-blue)'}
          foot={`of ${fmtNum(aiCum?.ai_classified_flows || 0)} scored · ${fmtNum(aiCum?.ai_unavailable_flows || 0)} unavailable`}
          tone={(aiCum?.ai_attack_flows || 0) > 0 ? 'high' : 'default'}
          icon={<BrainCircuit size={15} />}
        />
      </div>

      {snapshot?.ood_warning && (
        <NoticeBanner variant="warn">
          <strong>AI Domain-Shift Warning:</strong> {fmtRatio(aiRoll?.ood_rate_pct)} of recent
          AI-scored flows differ significantly from CIC-IDS2017 training data. Treat live AI
          classifications cautiously; rule-based alerts operate independently.
        </NoticeBanner>
      )}

      {/* Main Telemetry Chart + Protocol Distribution */}
      <div className="grid-2-asym">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Live Network Activity</div>
              <div className="card-sub">
                Packets per second from live header capture (no payloads stored)
              </div>
            </div>
            <button className="btn btn-sm" onClick={() => onNavigate('traffic')}>
              Traffic Analysis <ArrowRight size={12} />
            </button>
          </div>
          {ts.length === 0 ? (
            <EmptyState
              title="No live traffic captured yet"
              description="Open Live Monitoring, select a network interface, and start packet capture to stream real-time telemetry."
              action={
                <button className="btn btn-primary btn-sm" onClick={() => onNavigate('live')}>
                  Open Live Monitoring
                </button>
              }
            />
          ) : (
            <div style={{ width: '100%', height: 255 }}>
              <ResponsiveContainer>
                <AreaChart data={ts} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" />
                  <XAxis dataKey="label" tick={{ fill: '#7c8ba4', fontSize: 10.5 }} minTickGap={28} />
                  <YAxis tick={{ fill: '#7c8ba4', fontSize: 10.5 }} />
                  <Tooltip content={<ChartTooltip formatter={(v) => `${fmtNum(Number(v))} pkt/s`} />} />
                  <Area
                    type="monotone"
                    dataKey="packets_per_sec"
                    name="Packets/sec"
                    stroke="#38bdf8"
                    fill="rgba(56, 189, 248, 0.14)"
                    strokeWidth={2}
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
              <div className="card-title">Protocol Distribution</div>
              <div className="card-sub">Live captured packet counts by transport</div>
            </div>
          </div>
          <ProtocolChart protocolCounts={obs?.protocol_counts} height={175} />
        </div>
      </div>

      {/* Severity Distribution + Historical Forecasting & Model Summary */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">Threat Severity Distribution</div>
              <div className="card-sub">
                RULE_BASED session alerts grouped by severity ({alerts.length} total)
              </div>
            </div>
            <span className="badge badge-warn">RULE_BASED</span>
          </div>
          <SeverityChart alerts={alerts} height={195} />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <TrendingUp size={15} style={{ color: 'var(--accent-blue)' }} />
                Forecasting &amp; Dataset Benchmarks
              </div>
              <div className="card-sub">
                Offline CIC-IDS2017 replay &amp; verified training baselines (separate from live alerts)
              </div>
            </div>
            <button className="btn btn-sm" onClick={() => onNavigate('forecast')}>
              Forecasting <ArrowRight size={12} />
            </button>
          </div>

          {overviewErr ? (
            <NoticeBanner variant="warn">
              Dataset overview endpoint unavailable ({overviewErr}). Live monitoring operates independently.
            </NoticeBanner>
          ) : !overview ? (
            <LoadingState message="Loading dataset & forecasting summary..." />
          ) : (
            <div className="stack-12">
              <div className="kv-grid">
                <div className="kv-item">
                  <div className="kv-label">CIC-IDS2017 Flows</div>
                  <div className="kv-val mono">{fmtNum(overview.total_flows_analyzed)}</div>
                  <div className="field-hint">{fmtNum(overview.total_windows_1min)} 1-min windows</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Best Flow Detector</div>
                  <div className="kv-val" style={{ fontSize: 13 }}>
                    {overview.best_detection?.model || '—'}
                  </div>
                  <div className="field-hint mono">
                    F1 {fmtPct(overview.best_detection?.metrics?.f1)} (static)
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Selected Temporal Model</div>
                  <div className="kv-val" style={{ fontSize: 12.5 }}>
                    {overview.best_temporal_forecast?.model || '—'}
                  </div>
                  <div className="field-hint mono">
                    PR-AUC {overview.best_temporal_forecast?.avg_pr_auc?.toFixed(3) ?? '—'} · Brier{' '}
                    {overview.best_temporal_forecast?.avg_brier?.toFixed(3) ?? '—'}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">System Health</div>
                  <div className="kv-val" style={{ fontSize: 12.5, color: 'var(--status-ok)' }}>
                    {health ? `${health.status.toUpperCase()} · ${health.device.toUpperCase()}` : 'CHECKING'}
                  </div>
                  <div className="field-hint mono">
                    SHAP {health?.shap || 'N/A'} · XGB {health?.xgboost || 'N/A'}
                  </div>
                </div>
              </div>

              {preview && (
                <div
                  style={{
                    background: 'var(--bg-input)',
                    border: '1px solid var(--border)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '10px 12px',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 8,
                      flexWrap: 'wrap',
                    }}
                  >
                    <span className="kpi-label">
                      Replay Forecast Preview ({preview.model_arch.toUpperCase()} · {shortTs(preview.timestamp)})
                    </span>
                    <RiskBadge level={preview.overall_risk_level} />
                  </div>
                  <div className="mono" style={{ fontSize: 12, marginTop: 6 }}>
                    Next-5m risk: <strong>{fmtPct(preview.any_attack_nextK_probability)}</strong> ·
                    Peak step: <strong>{fmtPct(preview.peak_future_probability)}</strong>
                  </div>
                  <div className="field-hint" style={{ marginTop: 3 }}>
                    Progression: {preview.progression_chain.join(' → ')}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Recent Security Alerts */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert
                size={15}
                style={{ color: alerts.length > 0 ? 'var(--status-crit)' : 'var(--text-muted)' }}
              />
              Recent Security Alerts
              <span className="badge badge-warn">RULE_BASED</span>
            </div>
            <div className="card-sub">
              Click any alert row to inspect full TCP handshake evidence and MITRE ATT&amp;CK mapping
            </div>
          </div>
          <button className="btn btn-sm" onClick={() => onNavigate('detection')}>
            View All Detections <ArrowRight size={12} />
          </button>
        </div>
        <AlertTable
          alerts={alerts}
          mitreByAlert={mitreByAlert}
          maxRows={10}
          showFilters={true}
          selectedAlertId={selectedAlert?.alert_id}
          onSelectAlert={setSelectedAlert}
          emptyTitle="No suspicious activity alerts in this session"
          emptyDescription="Alerts generated by Tharanesh's live rule engine will appear here in real time."
        />
      </div>

      <AlertDetailDrawer
        alert={selectedAlert}
        mitre={selectedAlert ? mitreByAlert.get(selectedAlert.alert_id) : null}
        onClose={() => setSelectedAlert(null)}
      />
    </div>
  );
};
