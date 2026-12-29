import React from 'react';

interface TooltipPayloadEntry {
  name?: string;
  value?: number | string;
  color?: string;
  dataKey?: string;
}

export const ChartTooltip: React.FC<{
  active?: boolean;
  payload?: TooltipPayloadEntry[];
  label?: string | number;
  formatter?: (value: number | string, name: string) => string;
}> = ({ active, payload, label, formatter }) => {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="soc-tooltip">
      {label !== undefined && label !== '' && (
        <div className="soc-tooltip-label">{String(label)}</div>
      )}
      {payload.map((entry, idx) => {
        const name = entry.name || String(entry.dataKey || '');
        const raw = entry.value ?? '—';
        const val =
          formatter && raw !== '—'
            ? formatter(raw, name)
            : typeof raw === 'number'
              ? raw.toLocaleString(undefined, { maximumFractionDigits: 4 })
              : String(raw);
        return (
          <div className="soc-tooltip-row" key={`${name}-${idx}`}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--text-secondary)' }}>
              <span
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: 2,
                  background: entry.color || 'var(--accent-blue)',
                  display: 'inline-block',
                }}
              />
              {name}
            </span>
            <span className="mono" style={{ fontWeight: 600 }}>
              {val}
            </span>
          </div>
        );
      })}
    </div>
  );
};
