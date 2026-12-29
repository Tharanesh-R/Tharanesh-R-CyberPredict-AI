import React from 'react';
import { riskBadgeClass, severityBadgeClass } from '../services/formatters';

export const SeverityBadge: React.FC<{ severity: string | null | undefined }> = ({ severity }) => {
  const label = (severity || 'LOW').toUpperCase();
  return <span className={severityBadgeClass(label)}>{label}</span>;
};

export const LifecycleBadge: React.FC<{ active: boolean; lifecycle?: string }> = ({
  active,
  lifecycle,
}) => {
  const label = (lifecycle || (active ? 'ACTIVE' : 'HISTORICAL')).toUpperCase();
  const cls =
    label === 'ACTIVE'
      ? 'badge badge-crit'
      : label === 'RESOLVED'
        ? 'badge badge-ok'
        : 'badge badge-muted';
  return <span className={cls}>{label}</span>;
};

export const AiPredictionBadge: React.FC<{ prediction: string | null | undefined }> = ({
  prediction,
}) => {
  const p = (prediction || 'UNSUPPORTED').toUpperCase();
  if (p === 'ATTACK') return <span className="badge badge-crit">ATTACK</span>;
  if (p === 'NORMAL' || p === 'BENIGN') return <span className="badge badge-ok">{p}</span>;
  return <span className="badge badge-muted">AI UNAVAILABLE</span>;
};

export const RiskBadge: React.FC<{ level: string | null | undefined }> = ({ level }) => (
  <span className={riskBadgeClass(level)}>{(level || 'LOW').toUpperCase()}</span>
);
