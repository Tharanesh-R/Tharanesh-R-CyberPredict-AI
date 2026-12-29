import React from 'react';

export interface KpiCardProps {
  label: string;
  value: React.ReactNode;
  foot?: React.ReactNode;
  tone?: 'default' | 'blue' | 'ok' | 'warn' | 'high' | 'crit';
  icon?: React.ReactNode;
  valueColor?: string;
  valueSize?: number;
}

export const KpiCard: React.FC<KpiCardProps> = ({
  label,
  value,
  foot,
  tone = 'default',
  icon,
  valueColor,
  valueSize,
}) => {
  const toneCls = tone === 'default' ? '' : `tone-${tone}`;
  return (
    <div className={`kpi-card ${toneCls}`}>
      <div className="kpi-top">
        <span className="kpi-label">{label}</span>
        {icon && <span style={{ color: 'var(--text-muted)', display: 'inline-flex' }}>{icon}</span>}
      </div>
      <div
        className="kpi-value"
        style={{
          ...(valueColor ? { color: valueColor } : {}),
          ...(valueSize ? { fontSize: valueSize } : {}),
        }}
      >
        {value}
      </div>
      {foot && <div className="kpi-foot">{foot}</div>}
    </div>
  );
};
