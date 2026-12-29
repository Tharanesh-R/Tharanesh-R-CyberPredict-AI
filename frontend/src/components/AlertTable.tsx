import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import type { LiveAlert, LiveMitreMapping } from '../types/api';
import { filterAndSortAlerts, type AlertFilterOptions } from '../services/analytics';
import { fmtTime, maskIp } from '../services/formatters';
import { LifecycleBadge, SeverityBadge } from './StatusBadge';
import { EmptyState } from './StateViews';

export const AlertTable: React.FC<{
  alerts: LiveAlert[];
  mitreByAlert?: Map<string, LiveMitreMapping>;
  maskIps?: boolean;
  maxRows?: number;
  selectedAlertId?: string | null;
  onSelectAlert?: (alert: LiveAlert) => void;
  showFilters?: boolean;
  emptyTitle?: string;
  emptyDescription?: string;
}> = ({
  alerts,
  mitreByAlert,
  maskIps = false,
  maxRows = 50,
  selectedAlertId,
  onSelectAlert,
  showFilters = true,
  emptyTitle = 'No rule-based alerts recorded',
  emptyDescription = 'Suspicious activity alerts will appear here when live capture triggers configured thresholds.',
}) => {
  const [filters, setFilters] = useState<AlertFilterOptions>({
    search: '',
    severity: 'ALL',
    lifecycle: 'ALL',
    category: 'ALL',
    direction: 'ALL',
    sortBy: 'newest',
  });

  const categories = useMemo(
    () => Array.from(new Set(alerts.map((a) => a.detection_category))).sort(),
    [alerts]
  );

  const filtered = useMemo(() => filterAndSortAlerts(alerts, filters), [alerts, filters]);
  const visible = filtered.slice(0, maxRows);

  const hasActiveFilter =
    filters.search !== '' ||
    filters.severity !== 'ALL' ||
    filters.lifecycle !== 'ALL' ||
    filters.category !== 'ALL' ||
    filters.direction !== 'ALL';

  const resetFilters = () =>
    setFilters({
      search: '',
      severity: 'ALL',
      lifecycle: 'ALL',
      category: 'ALL',
      direction: 'ALL',
      sortBy: 'newest',
    });

  return (
    <div className="stack-12">
      {showFilters && (
        <div className="controls-row">
          <div className="input-icon-wrap">
            <Search size={14} />
            <input
              className="input"
              placeholder="Search IP, port, alert ID, category, reason..."
              value={filters.search}
              onChange={(e) => setFilters((f) => ({ ...f, search: e.target.value }))}
              aria-label="Search alerts"
            />
          </div>
          <select
            className="select"
            value={filters.severity}
            onChange={(e) => setFilters((f) => ({ ...f, severity: e.target.value }))}
            aria-label="Filter by severity"
          >
            <option value="ALL">All Severities</option>
            <option value="CRITICAL">Critical</option>
            <option value="HIGH">High</option>
            <option value="MEDIUM">Medium</option>
            <option value="LOW">Low</option>
          </select>
          <select
            className="select"
            value={filters.lifecycle}
            onChange={(e) => setFilters((f) => ({ ...f, lifecycle: e.target.value }))}
            aria-label="Filter by lifecycle state"
          >
            <option value="ALL">All States</option>
            <option value="ACTIVE">Active</option>
            <option value="RESOLVED">Resolved</option>
            <option value="HISTORICAL">Historical</option>
          </select>
          <select
            className="select"
            value={filters.category}
            onChange={(e) => setFilters((f) => ({ ...f, category: e.target.value }))}
            aria-label="Filter by category"
          >
            <option value="ALL">All Categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
          <select
            className="select"
            value={filters.direction}
            onChange={(e) => setFilters((f) => ({ ...f, direction: e.target.value }))}
            aria-label="Filter by direction"
          >
            <option value="ALL">All Directions</option>
            <option value="INCOMING_TO_HOST">Incoming to Host</option>
            <option value="LOCAL_OUTBOUND">Local Outbound</option>
            <option value="INTERNAL_LOOPBACK">Internal / Loopback</option>
          </select>
          <select
            className="select"
            value={filters.sortBy}
            onChange={(e) =>
              setFilters((f) => ({ ...f, sortBy: e.target.value as AlertFilterOptions['sortBy'] }))
            }
            aria-label="Sort alerts"
          >
            <option value="newest">Sort: Newest</option>
            <option value="severity">Sort: Severity</option>
            <option value="ports">Sort: Port Spread</option>
          </select>
          {hasActiveFilter && (
            <button className="btn btn-sm" onClick={resetFilters}>
              Clear ({filtered.length}/{alerts.length})
            </button>
          )}
        </div>
      )}

      {visible.length === 0 ? (
        <EmptyState
          title={hasActiveFilter ? 'No alerts match your current filters' : emptyTitle}
          description={hasActiveFilter ? 'Adjust or clear the search and filter controls above.' : emptyDescription}
          action={
            hasActiveFilter ? (
              <button className="btn btn-sm" onClick={resetFilters}>
                Reset Filters
              </button>
            ) : undefined
          }
        />
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Alert / Time</th>
                <th>State</th>
                <th>Severity</th>
                <th>Category</th>
                <th>Source → Destination</th>
                <th className="text-right">Ports</th>
                {mitreByAlert && <th>MITRE</th>}
                <th>Evidence Summary</th>
              </tr>
            </thead>
            <tbody>
              {visible.map((a) => {
                const mitre = mitreByAlert?.get(a.alert_id);
                const rowClasses = [
                  onSelectAlert ? 'clickable' : '',
                  a.active ? 'row-flagged' : '',
                  selectedAlertId === a.alert_id ? 'row-selected' : '',
                ]
                  .filter(Boolean)
                  .join(' ');
                return (
                  <tr
                    key={a.alert_id}
                    className={rowClasses || undefined}
                    onClick={() => onSelectAlert?.(a)}
                    tabIndex={onSelectAlert ? 0 : undefined}
                    onKeyDown={(e) => {
                      if (onSelectAlert && (e.key === 'Enter' || e.key === ' ')) {
                        e.preventDefault();
                        onSelectAlert(a);
                      }
                    }}
                  >
                    <td className="mono" style={{ whiteSpace: 'nowrap' }}>
                      <div style={{ fontWeight: 600 }}>{a.alert_id}</div>
                      <div className="text-muted" style={{ fontSize: 11 }}>
                        {fmtTime(a.last_seen || a.timestamp)}
                      </div>
                    </td>
                    <td>
                      <LifecycleBadge active={a.active} lifecycle={a.lifecycle} />
                    </td>
                    <td>
                      <SeverityBadge severity={a.severity} />
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {a.detection_category}
                    </td>
                    <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>
                      {maskIp(a.source_ip, maskIps)} → {maskIp(a.destination_ip, maskIps)}
                      {a.destination_port ? `:${a.destination_port}` : ''}
                    </td>
                    <td className="text-right mono">{a.distinct_dst_ports}</td>
                    {mitreByAlert && (
                      <td>
                        {mitre ? (
                          <span className="badge badge-violet">{mitre.technique_id}</span>
                        ) : (
                          <span className="text-muted" style={{ fontSize: 11 }}>—</span>
                        )}
                      </td>
                    )}
                    <td style={{ fontSize: 12, maxWidth: 340, color: 'var(--text-secondary)' }}>
                      {a.detection_reason}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {filtered.length > maxRows && (
        <div className="field-hint">
          Showing {visible.length} of {filtered.length} matching alerts.
        </div>
      )}
    </div>
  );
};
