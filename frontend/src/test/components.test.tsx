import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { AiPredictionBadge, LifecycleBadge, SeverityBadge } from '../components/StatusBadge';
import { EmptyState, ErrorState } from '../components/StateViews';
import { AlertTable } from '../components/AlertTable';
import { AlertDetailDrawer } from '../components/AlertDetailDrawer';
import type { LiveAlert, LiveMitreMapping } from '../types/api';

const mockAlerts: LiveAlert[] = [
  {
    alert_id: 'ALT-101',
    timestamp: '2026-12-29T11:00:00Z',
    last_seen: '2026-12-29T11:01:00Z',
    detection_method: 'RULE_BASED',
    status: 'SUSPICIOUS_ACTIVITY',
    severity: 'CRITICAL',
    detection_category: 'TCP_PORT_SCAN',
    traffic_direction: 'INCOMING_TO_HOST',
    source_ip: '10.1.140.55',
    destination_ip: '10.1.140.21',
    distinct_dst_ports: 12,
    ports_sample: [8080, 8081, 8082],
    syn_attempts: 12,
    refused_connections: 9,
    detection_reason: 'Probed 12 ports rapidly',
    active: true,
    lifecycle: 'ACTIVE',
  },
  {
    alert_id: 'ALT-102',
    timestamp: '2026-12-29T10:55:00Z',
    detection_method: 'RULE_BASED',
    status: 'SUSPICIOUS_ACTIVITY',
    severity: 'MEDIUM',
    detection_category: 'FAILED_CONNECTION_BURST',
    traffic_direction: 'LOCAL_OUTBOUND',
    source_ip: '10.1.140.21',
    destination_ip: '10.1.140.90',
    distinct_dst_ports: 1,
    detection_reason: 'Repeated refused RST burst',
    active: false,
    lifecycle: 'RESOLVED',
  },
];

const mockMitre: LiveMitreMapping = {
  alert_id: 'ALT-101',
  source_type: 'RULE_BASED',
  detection_category: 'TCP_PORT_SCAN',
  traffic_direction: 'INCOMING_TO_HOST',
  source_ip: '10.1.140.55',
  destination_ip: '10.1.140.21',
  technique_id: 'T1046',
  technique_name: 'Network Service Discovery',
  tactic: 'Discovery',
  explanation: 'Consistent with probing 12 TCP ports.',
  evidence: ['12 distinct destination ports'],
  confidence_level: 'HIGH',
  limitations: 'Behavioral similarity only.',
};

describe('StatusBadge components', () => {
  it('renders severity, lifecycle, and AI unavailable honesty badge', () => {
    render(
      <div>
        <SeverityBadge severity="CRITICAL" />
        <LifecycleBadge active={true} lifecycle="ACTIVE" />
        <AiPredictionBadge prediction="UNSUPPORTED" />
      </div>
    );
    expect(screen.getByText('CRITICAL')).toBeInTheDocument();
    expect(screen.getByText('ACTIVE')).toBeInTheDocument();
    expect(screen.getByText('AI UNAVAILABLE')).toBeInTheDocument();
  });
});

describe('StateViews', () => {
  it('renders empty state and retryable error state', () => {
    const onRetry = vi.fn();
    render(
      <div>
        <EmptyState title="No alerts yet" description="Waiting for capture" />
        <ErrorState message="API 503: offline" onRetry={onRetry} />
      </div>
    );
    expect(screen.getByText('No alerts yet')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /retry/i }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});

describe('AlertTable & AlertDetailDrawer', () => {
  it('filters alerts by search query and selects row', () => {
    const onSelect = vi.fn();
    const mitreMap = new Map([['ALT-101', mockMitre]]);
    render(
      <AlertTable
        alerts={mockAlerts}
        mitreByAlert={mitreMap}
        onSelectAlert={onSelect}
      />
    );

    expect(screen.getByText('ALT-101')).toBeInTheDocument();
    expect(screen.getByText('ALT-102')).toBeInTheDocument();
    expect(screen.getByText('T1046')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Search alerts'), { target: { value: '10.1.140.55' } });
    expect(screen.getByText('ALT-101')).toBeInTheDocument();
    expect(screen.queryByText('ALT-102')).not.toBeInTheDocument();

    fireEvent.click(screen.getByText('ALT-101'));
    expect(onSelect).toHaveBeenCalledWith(mockAlerts[0]);
  });

  it('displays alert evidence and MITRE limitation inside drawer', () => {
    const onClose = vi.fn();
    render(
      <AlertDetailDrawer
        alert={mockAlerts[0]}
        mitre={mockMitre}
        onClose={onClose}
      />
    );
    expect(screen.getByText('ALT-101')).toBeInTheDocument();
    expect(screen.getByText('T1046')).toBeInTheDocument();
    expect(screen.getByText('Network Service Discovery')).toBeInTheDocument();
    expect(screen.getByText(':8080')).toBeInTheDocument();
    expect(screen.getByText(/Behavioral similarity only/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /close alert drawer/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
