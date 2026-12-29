import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';
import type { LiveAlert } from '../types/api';
import { computeSeverityDistribution } from '../services/analytics';
import { ChartTooltip } from './ChartTooltip';
import { EmptyState } from './StateViews';

export const SeverityChart: React.FC<{ alerts: LiveAlert[]; height?: number }> = ({
  alerts,
  height = 200,
}) => {
  const data = computeSeverityDistribution(alerts);
  const total = data.reduce((sum, d) => sum + d.count, 0);

  if (total === 0) {
    return (
      <EmptyState
        title="No alerts in session"
        description="Severity distribution populates from real RULE_BASED alerts."
      />
    );
  }

  return (
    <div className="stack-12">
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" vertical={false} />
            <XAxis
              dataKey="severity"
              tick={{ fill: '#7c8ba4', fontSize: 11, fontFamily: 'var(--font-mono)' }}
              axisLine={{ stroke: '#1e2b42' }}
              tickLine={false}
            />
            <YAxis
              allowDecimals={false}
              tick={{ fill: '#7c8ba4', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(56, 189, 248, 0.06)' }} />
            <Bar dataKey="count" name="Total Alerts" radius={[4, 4, 0, 0]} isAnimationActive={false}>
              {data.map((entry) => (
                <Cell key={entry.severity} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="grid-4" style={{ gap: 8 }}>
        {data.map((d) => (
          <div key={d.severity} className="kv-item" style={{ padding: '7px 9px' }}>
            <div className="kv-label" style={{ color: d.color }}>{d.severity}</div>
            <div className="mono" style={{ fontSize: 14, fontWeight: 700, marginTop: 2 }}>
              {d.count}{' '}
              <span className="text-muted" style={{ fontSize: 10.5, fontWeight: 500 }}>
                ({d.activeCount} act)
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
