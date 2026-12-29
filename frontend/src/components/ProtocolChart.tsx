import React from 'react';
import { ResponsiveContainer, PieChart, Pie, Cell, Tooltip } from 'recharts';
import { buildProtocolData } from '../services/analytics';
import { fmtNum, PROTOCOL_COLORS } from '../services/formatters';
import { ChartTooltip } from './ChartTooltip';
import { EmptyState } from './StateViews';

export const ProtocolChart: React.FC<{
  protocolCounts: Record<string, number> | undefined;
  height?: number;
}> = ({ protocolCounts, height = 200 }) => {
  const data = buildProtocolData(protocolCounts);

  if (data.length === 0) {
    return (
      <EmptyState
        title="No packets captured yet"
        description="Protocol mix updates live as packet metadata headers arrive."
      />
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={48}
              outerRadius={76}
              paddingAngle={2}
              stroke="#121a2d"
              strokeWidth={2}
              isAnimationActive={false}
            >
              {data.map((entry) => (
                <Cell key={entry.name} fill={PROTOCOL_COLORS[entry.name] || '#64748b'} />
              ))}
            </Pie>
            <Tooltip
              content={
                <ChartTooltip
                  formatter={(v) => `${fmtNum(Number(v))} pkts`}
                />
              }
            />
          </PieChart>
        </ResponsiveContainer>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {data.map((d) => (
          <div
            key={d.name}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: 12,
              paddingBottom: 4,
              borderBottom: '1px solid var(--border)',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: 2,
                  background: PROTOCOL_COLORS[d.name] || '#64748b',
                }}
              />
              <span className="mono" style={{ fontWeight: 600 }}>{d.name}</span>
            </span>
            <span className="mono text-secondary">
              {fmtNum(d.value)} <span className="text-muted">({d.pct.toFixed(1)}%)</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};
