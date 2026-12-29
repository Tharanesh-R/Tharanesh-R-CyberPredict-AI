import { describe, expect, it } from 'vitest';
import {
  buildMitreMatrix,
  buildProtocolData,
  computeCategoryBreakdown,
  computeSeverityDistribution,
  filterAndSortAlerts,
} from '../services/analytics';
import {
  fmtBytes,
  fmtPct,
  fmtUptime,
  maskIp,
  portLabel,
  protocolName,
} from '../services/formatters';
import type { LiveAlert, LiveMitreMapping, MitreKbMapping } from '../types/api';

const sampleAlerts: LiveAlert[] = [
  {
    alert_id: 'ALT-001',
    timestamp: '2026-12-29T10:00:00Z',
    last_seen: '2026-12-29T10:02:00Z',
    detection_method: 'RULE_BASED',
    status: 'SUSPICIOUS_ACTIVITY',
    severity: 'CRITICAL',
    detection_category: 'TCP_PORT_SCAN',
    traffic_direction: 'INCOMING_TO_HOST',
    source_ip: '10.1.140.50',
    destination_ip: '10.1.140.21',
    distinct_dst_ports: 24,
    detection_reason: 'Scanned 24 distinct TCP ports within 30s',
    active: true,
    lifecycle: 'ACTIVE',
  },
  {
    alert_id: 'ALT-002',
    timestamp: '2026-12-29T10:01:00Z',
    last_seen: '2026-12-29T10:01:30Z',
    detection_method: 'RULE_BASED',
    status: 'SUSPICIOUS_ACTIVITY',
    severity: 'HIGH',
    detection_category: 'REPEATED_TCP_ATTEMPTS',
    traffic_direction: 'LOCAL_OUTBOUND',
    source_ip: '10.1.140.21',
    destination_ip: '10.1.140.99',
    destination_port: 8080,
    distinct_dst_ports: 1,
    detection_reason: 'Repeated TCP attempts to port 8080',
    active: false,
    lifecycle: 'RESOLVED',
  },
  {
    alert_id: 'ALT-003',
    timestamp: '2026-12-29T09:50:00Z',
    last_seen: '2026-12-29T09:55:00Z',
    detection_method: 'RULE_BASED',
    status: 'SUSPICIOUS_ACTIVITY',
    severity: 'MEDIUM',
    detection_category: 'TCP_PORT_SCAN',
    traffic_direction: 'INCOMING_TO_HOST',
    source_ip: '192.168.42.8',
    destination_ip: '192.168.42.1',
    distinct_dst_ports: 6,
    detection_reason: 'Probed 6 ports',
    active: false,
    lifecycle: 'HISTORICAL',
  },
];

describe('filterAndSortAlerts', () => {
  const base = {
    search: '',
    severity: 'ALL',
    lifecycle: 'ALL',
    category: 'ALL',
    direction: 'ALL',
    sortBy: 'newest' as const,
  };

  it('sorts newest first by default', () => {
    const res = filterAndSortAlerts(sampleAlerts, base);
    expect(res.map((a) => a.alert_id)).toEqual(['ALT-001', 'ALT-002', 'ALT-003']);
  });

  it('filters by severity, lifecycle, category, direction, and search', () => {
    expect(filterAndSortAlerts(sampleAlerts, { ...base, severity: 'HIGH' }).map((a) => a.alert_id)).toEqual(['ALT-002']);
    expect(filterAndSortAlerts(sampleAlerts, { ...base, lifecycle: 'ACTIVE' }).map((a) => a.alert_id)).toEqual(['ALT-001']);
    expect(filterAndSortAlerts(sampleAlerts, { ...base, category: 'TCP_PORT_SCAN' })).toHaveLength(2);
    expect(filterAndSortAlerts(sampleAlerts, { ...base, direction: 'LOCAL_OUTBOUND' }).map((a) => a.alert_id)).toEqual(['ALT-002']);
    expect(filterAndSortAlerts(sampleAlerts, { ...base, search: '8080' }).map((a) => a.alert_id)).toEqual(['ALT-002']);
  });

  it('sorts by port spread descending', () => {
    const res = filterAndSortAlerts(sampleAlerts, { ...base, sortBy: 'ports' });
    expect(res.map((a) => a.distinct_dst_ports)).toEqual([24, 6, 1]);
  });
});

describe('distributions and MITRE matrix', () => {
  it('computes severity distribution accurately', () => {
    const dist = computeSeverityDistribution(sampleAlerts);
    expect(dist.find((d) => d.severity === 'CRITICAL')).toMatchObject({ count: 1, activeCount: 1 });
    expect(dist.find((d) => d.severity === 'HIGH')).toMatchObject({ count: 1, activeCount: 0 });
    expect(dist.find((d) => d.severity === 'MEDIUM')).toMatchObject({ count: 1, activeCount: 0 });
    expect(dist.find((d) => d.severity === 'LOW')).toMatchObject({ count: 0, activeCount: 0 });
  });

  it('computes category breakdown sorted by count', () => {
    const cats = computeCategoryBreakdown(sampleAlerts);
    expect(cats[0]).toEqual({ category: 'TCP_PORT_SCAN', count: 2, activeCount: 1 });
    expect(cats[1]).toEqual({ category: 'REPEATED_TCP_ATTEMPTS', count: 1, activeCount: 0 });
  });

  it('computes protocol percentages and drops zero entries', () => {
    const proto = buildProtocolData({ TCP: 75, UDP: 25, ICMP: 0 });
    expect(proto).toHaveLength(2);
    expect(proto[0]).toEqual({ name: 'TCP', value: 75, pct: 75 });
    expect(proto[1]).toEqual({ name: 'UDP', value: 25, pct: 25 });
  });

  it('builds MITRE matrix in kill-chain order with live hit overlays', () => {
    const kb: MitreKbMapping[] = [
      {
        attack_category: 'PortScan',
        stage: 'Reconnaissance',
        dataset: 'CIC-IDS2017',
        technique_id: 'T1046',
        technique_name: 'Network Service Discovery',
        tactic: 'Discovery',
        required_indicators: ['Elevated ports'],
        limitations: 'May be authorized scan',
      },
      {
        attack_category: 'DDoS',
        stage: 'DoS_DDoS',
        dataset: 'CIC-IDS2017',
        technique_id: 'T1498',
        technique_name: 'Network Denial of Service',
        tactic: 'Impact',
        required_indicators: ['High volume'],
        limitations: 'May be flash crowd',
      },
    ];
    const live: LiveMitreMapping[] = [
      {
        alert_id: 'ALT-001',
        source_type: 'RULE_BASED',
        detection_category: 'TCP_PORT_SCAN',
        traffic_direction: 'INCOMING_TO_HOST',
        source_ip: '10.1.140.50',
        destination_ip: '10.1.140.21',
        technique_id: 'T1046',
        technique_name: 'Network Service Discovery',
        tactic: 'Discovery',
        explanation: 'Probed 24 ports',
        evidence: ['24 distinct destination ports'],
        confidence_level: 'HIGH',
        limitations: 'Behavioral similarity only',
      },
    ];

    const matrix = buildMitreMatrix(kb, live);
    expect(matrix.map((c) => c.tactic)).toEqual(['Discovery', 'Impact']);
    expect(matrix[0].liveHitCount).toBe(1);
    expect(matrix[0].techniques[0].liveHits).toHaveLength(1);
    expect(matrix[1].liveHitCount).toBe(0);
  });
});

describe('formatters', () => {
  it('masks IPv4 and IPv6 addresses when enabled', () => {
    expect(maskIp('10.1.140.21', false)).toBe('10.1.140.21');
    expect(maskIp('10.1.140.21', true)).toBe('10.1.•••.•••');
    expect(maskIp('fe80::1:2:3', true)).toBe('fe80::•••');
  });

  it('formats numbers, bytes, percentages, uptime, ports, and protocols', () => {
    expect(fmtBytes(512)).toBe('512 B');
    expect(fmtBytes(2048)).toBe('2.0 KB');
    expect(fmtPct(0.8435)).toBe('84.4%');
    expect(fmtPct(null)).toBe('—');
    expect(fmtUptime(3661)).toBe('1h 1m 1s');
    expect(portLabel(443)).toBe('443 (HTTPS)');
    expect(portLabel(9999)).toBe('9999');
    expect(protocolName(6)).toBe('TCP');
    expect(protocolName(17)).toBe('UDP');
  });
});
