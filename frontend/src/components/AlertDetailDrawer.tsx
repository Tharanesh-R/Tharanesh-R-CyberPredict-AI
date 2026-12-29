import React, { useEffect } from 'react';
import { ShieldAlert, X } from 'lucide-react';
import type { LiveAlert, LiveMitreMapping } from '../types/api';
import { fmtDateTime, fmtNum, maskIp } from '../services/formatters';
import { LifecycleBadge, SeverityBadge } from './StatusBadge';
import { NoticeBanner } from './StateViews';

export const AlertDetailDrawer: React.FC<{
  alert: LiveAlert | null;
  mitre?: LiveMitreMapping | null;
  maskIps?: boolean;
  onClose: () => void;
}> = ({ alert, mitre, maskIps = false, onClose }) => {
  useEffect(() => {
    if (!alert) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [alert, onClose]);

  if (!alert) return null;

  const ev = alert.evidence || {};
  const ports = ev.ports_sample || alert.ports_sample || [];
  const synAttempts = ev.syn_attempts ?? alert.syn_attempts ?? 0;
  const synRetrans = ev.syn_retransmits ?? alert.syn_retransmits ?? 0;
  const established = ev.successful_connections ?? alert.successful_connections ?? 0;
  const refused = ev.refused_connections ?? alert.refused_connections ?? 0;
  const timeouts = ev.timeout_connections ?? alert.timeout_connections ?? 0;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Alert ${alert.alert_id} details`}
      onClick={onClose}
    >
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div style={{ minWidth: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <ShieldAlert size={16} style={{ color: 'var(--status-crit)' }} />
              <span className="mono" style={{ fontWeight: 700, fontSize: 15 }}>
                {alert.alert_id}
              </span>
              <SeverityBadge severity={alert.severity} />
              <LifecycleBadge active={alert.active} lifecycle={alert.lifecycle} />
            </div>
            <div className="mono text-muted" style={{ fontSize: 11.5, marginTop: 4 }}>
              {alert.detection_category}
              {alert.pattern_subtype ? ` · ${alert.pattern_subtype}` : ''}
            </div>
          </div>
          <button className="btn btn-sm" onClick={onClose} aria-label="Close alert drawer">
            <X size={14} /> Close
          </button>
        </div>

        <div className="drawer-body">
          <NoticeBanner variant="warn">
            <strong>{alert.detection_method || 'RULE_BASED'}:</strong> This alert reflects a deterministic
            traffic-pattern threshold match — not an AI model prediction or confirmed attack.
          </NoticeBanner>

          <div>
            <div className="kpi-label" style={{ marginBottom: 6 }}>Detection Reason</div>
            <div
              style={{
                background: 'var(--bg-input)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 12px',
                fontSize: 13,
                lineHeight: 1.5,
              }}
            >
              {alert.detection_reason}
            </div>
          </div>

          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-label">Source IP</div>
              <div className="kv-val mono">{maskIp(alert.source_ip, maskIps)}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Destination IP</div>
              <div className="kv-val mono">
                {maskIp(alert.destination_ip, maskIps)}
                {alert.destination_port ? `:${alert.destination_port}` : ''}
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Traffic Direction</div>
              <div className="kv-val mono" style={{ fontSize: 12 }}>
                {alert.traffic_direction || ev.traffic_direction || 'UNKNOWN'}
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Observation Window</div>
              <div className="kv-val mono">{ev.window_seconds ?? 30}s</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">First / Last Seen</div>
              <div className="kv-val mono" style={{ fontSize: 11.5 }}>
                {fmtDateTime(alert.timestamp)}
                <br />
                <span className="text-muted">{fmtDateTime(alert.last_seen || alert.timestamp)}</span>
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Resolved At</div>
              <div className="kv-val mono" style={{ fontSize: 11.5 }}>
                {alert.resolved_at ? fmtDateTime(alert.resolved_at) : 'Still active / unresolved'}
              </div>
            </div>
          </div>

          <div>
            <div className="kpi-label" style={{ marginBottom: 6 }}>Packet &amp; TCP Handshake Evidence</div>
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-label">Distinct Dst Ports</div>
                <div className="kv-val mono">{fmtNum(alert.distinct_dst_ports)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">SYN Attempts (Retrans)</div>
                <div className="kv-val mono">
                  {fmtNum(synAttempts)} <span className="text-muted">({fmtNum(synRetrans)})</span>
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Established (SYN+ACK)</div>
                <div className="kv-val mono" style={{ color: 'var(--status-ok)' }}>
                  {fmtNum(established)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Refused (SYN→RST)</div>
                <div className="kv-val mono" style={{ color: refused > 0 ? 'var(--status-high)' : undefined }}>
                  {fmtNum(refused)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Timed-Out SYNs</div>
                <div className="kv-val mono" style={{ color: timeouts > 0 ? 'var(--status-warn)' : undefined }}>
                  {fmtNum(timeouts)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Suppressed Duplicates</div>
                <div className="kv-val mono">{fmtNum(alert.suppressed_duplicates || 0)}</div>
              </div>
            </div>
          </div>

          {ports.length > 0 && (
            <div>
              <div className="kpi-label" style={{ marginBottom: 6 }}>Sampled Destination Ports</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {ports.map((p) => (
                  <span key={p} className="badge badge-muted">
                    :{p}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div>
            <div className="kpi-label" style={{ marginBottom: 6 }}>MITRE ATT&amp;CK Context</div>
            {mitre ? (
              <div
                style={{
                  background: 'var(--bg-input)',
                  border: '1px solid var(--accent-violet-border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '12px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <span className="badge badge-violet">{mitre.technique_id}</span>
                  <strong style={{ fontSize: 13 }}>{mitre.technique_name}</strong>
                  <span className="badge badge-muted">{mitre.tactic}</span>
                  <span className="badge badge-cyan">{mitre.confidence_level}</span>
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                  {mitre.explanation}
                </div>
                {mitre.evidence.length > 0 && (
                  <ul style={{ paddingLeft: 18, fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    {mitre.evidence.map((item, i) => (
                      <li key={i} className="mono">{item}</li>
                    ))}
                  </ul>
                )}
                <div style={{ fontSize: 11.5, color: 'var(--status-warn)' }}>
                  <strong>Limitation:</strong> {mitre.limitations}
                </div>
              </div>
            ) : (
              <div className="state-box" style={{ padding: 14, fontSize: 12 }}>
                No MITRE ATT&amp;CK technique assigned — current alert evidence does not meet mapping thresholds.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
