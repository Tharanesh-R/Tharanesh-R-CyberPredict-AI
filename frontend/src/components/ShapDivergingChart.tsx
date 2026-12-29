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
  ReferenceLine,
} from 'recharts';
import type { ShapLocalContribution } from '../types/api';
import { ChartTooltip } from './ChartTooltip';

export const ShapDivergingChart: React.FC<{
  contributions: ShapLocalContribution[];
  height?: number;
  showTable?: boolean;
}> = ({ contributions, height = 280, showTable = true }) => {
  const sorted = [...contributions].sort(
    (a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)
  );

  return (
    <div className="stack-12">
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <BarChart
            data={sorted}
            layout="vertical"
            margin={{ top: 6, right: 20, left: 12, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2b42" horizontal={false} />
            <XAxis
              type="number"
              tick={{ fill: '#7c8ba4', fontSize: 10.5 }}
              axisLine={{ stroke: '#1e2b42' }}
            />
            <YAxis
              type="category"
              dataKey="feature"
              width={160}
              tick={{ fill: '#b4c0d3', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
            <Tooltip
              content={
                <ChartTooltip
                  formatter={(v) => {
                    const n = Number(v);
                    return `${n >= 0 ? '+' : ''}${n.toFixed(5)}`;
                  }}
                />
              }
              cursor={{ fill: 'rgba(56, 189, 248, 0.06)' }}
            />
            <Bar dataKey="shap_value" name="SHAP Value" radius={[2, 2, 2, 2]} isAnimationActive={false}>
              {sorted.map((c, idx) => (
                <Cell
                  key={`${c.feature}-${idx}`}
                  fill={c.shap_value >= 0 ? '#ef4444' : '#10b981'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {showTable && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th className="text-right">Observed Value</th>
                <th className="text-right">SHAP Attribution</th>
                <th>Direction</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((c) => (
                <tr key={c.feature}>
                  <td className="mono" style={{ fontSize: 11.5 }}>{c.feature}</td>
                  <td className="text-right mono" style={{ fontSize: 11.5 }}>
                    {c.feature_value !== null && c.feature_value !== undefined
                      ? c.feature_value.toLocaleString(undefined, { maximumFractionDigits: 4 })
                      : '—'}
                  </td>
                  <td
                    className="text-right mono"
                    style={{
                      fontSize: 11.5,
                      fontWeight: 600,
                      color: c.shap_value >= 0 ? '#f87171' : '#34d399',
                    }}
                  >
                    {c.shap_value >= 0 ? '+' : ''}
                    {c.shap_value.toFixed(5)}
                  </td>
                  <td>
                    <span className={c.shap_value >= 0 ? 'badge badge-crit' : 'badge badge-ok'}>
                      {c.shap_value >= 0 ? 'Increases Risk' : 'Decreases Risk'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
