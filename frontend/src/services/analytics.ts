import type { LiveAlert, LiveMitreMapping, MitreKbMapping } from '../types/api';
import { SEVERITY_COLORS } from './formatters';

export interface AlertFilterOptions {
  search: string;
  severity: string;
  lifecycle: string;
  category: string;
  direction: string;
  sortBy: 'newest' | 'severity' | 'ports';
}

const SEVERITY_RANK: Record<string, number> = {
  CRITICAL: 4,
  HIGH: 3,
  MEDIUM: 2,
  LOW: 1,
};

export function filterAndSortAlerts(
  alerts: LiveAlert[],
  filters: AlertFilterOptions
): LiveAlert[] {
  const q = filters.search.trim().toLowerCase();

  const filtered = alerts.filter((a) => {
    if (filters.severity && filters.severity !== 'ALL') {
      if ((a.severity || '').toUpperCase() !== filters.severity) return false;
    }
    if (filters.lifecycle && filters.lifecycle !== 'ALL') {
      const life = (a.lifecycle || (a.active ? 'ACTIVE' : 'HISTORICAL')).toUpperCase();
      if (life !== filters.lifecycle) return false;
    }
    if (filters.category && filters.category !== 'ALL') {
      if (a.detection_category !== filters.category) return false;
    }
    if (filters.direction && filters.direction !== 'ALL') {
      if (a.traffic_direction !== filters.direction) return false;
    }
    if (q) {
      const hay = [
        a.alert_id,
        a.source_ip,
        a.destination_ip,
        a.destination_port ? String(a.destination_port) : '',
        a.detection_category,
        a.detection_reason,
        a.pattern_subtype || '',
      ]
        .join(' ')
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  return [...filtered].sort((a, b) => {
    if (filters.sortBy === 'severity') {
      const sr =
        (SEVERITY_RANK[(b.severity || '').toUpperCase()] || 0) -
        (SEVERITY_RANK[(a.severity || '').toUpperCase()] || 0);
      if (sr !== 0) return sr;
    } else if (filters.sortBy === 'ports') {
      const pr = (b.distinct_dst_ports || 0) - (a.distinct_dst_ports || 0);
      if (pr !== 0) return pr;
    }
    const ta = new Date(a.last_seen || a.timestamp).getTime() || 0;
    const tb = new Date(b.last_seen || b.timestamp).getTime() || 0;
    return tb - ta;
  });
}

export interface SeverityDatum {
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';
  count: number;
  activeCount: number;
  color: string;
}

export function computeSeverityDistribution(alerts: LiveAlert[]): SeverityDatum[] {
  const levels: Array<'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'> = [
    'CRITICAL',
    'HIGH',
    'MEDIUM',
    'LOW',
  ];
  const counts: Record<string, { total: number; active: number }> = {
    CRITICAL: { total: 0, active: 0 },
    HIGH: { total: 0, active: 0 },
    MEDIUM: { total: 0, active: 0 },
    LOW: { total: 0, active: 0 },
  };
  for (const a of alerts) {
    const s = (a.severity || 'LOW').toUpperCase();
    const key = s in counts ? s : 'LOW';
    counts[key].total += 1;
    if (a.active) counts[key].active += 1;
  }
  return levels.map((lvl) => ({
    severity: lvl,
    count: counts[lvl].total,
    activeCount: counts[lvl].active,
    color: SEVERITY_COLORS[lvl],
  }));
}

export function computeCategoryBreakdown(
  alerts: LiveAlert[]
): { category: string; count: number; activeCount: number }[] {
  const map = new Map<string, { count: number; activeCount: number }>();
  for (const a of alerts) {
    const cur = map.get(a.detection_category) || { count: 0, activeCount: 0 };
    cur.count += 1;
    if (a.active) cur.activeCount += 1;
    map.set(a.detection_category, cur);
  }
  return Array.from(map.entries())
    .map(([category, v]) => ({ category, count: v.count, activeCount: v.activeCount }))
    .sort((a, b) => b.count - a.count);
}

/** Enterprise tactic order matching MITRE ATT&CK kill-chain progression. */
export const MITRE_TACTIC_ORDER = [
  'Reconnaissance',
  'Initial Access',
  'Persistence',
  'Credential Access',
  'Discovery',
  'Lateral Movement',
  'Command and Control',
  'Impact',
];

export interface MitreMatrixTechnique {
  technique_id: string;
  technique_name: string;
  tactic: string;
  datasets: string[];
  categories: string[];
  kbEntries: MitreKbMapping[];
  liveHits: LiveMitreMapping[];
}

export interface MitreMatrixColumn {
  tactic: string;
  techniques: MitreMatrixTechnique[];
  liveHitCount: number;
}

export function buildMitreMatrix(
  kbMappings: MitreKbMapping[],
  liveMappings: LiveMitreMapping[]
): MitreMatrixColumn[] {
  const byTactic = new Map<string, Map<string, MitreMatrixTechnique>>();

  const ensureEntry = (tactic: string, techId: string, techName: string): MitreMatrixTechnique => {
    if (!byTactic.has(tactic)) byTactic.set(tactic, new Map());
    const tMap = byTactic.get(tactic)!;
    if (!tMap.has(techId)) {
      tMap.set(techId, {
        technique_id: techId,
        technique_name: techName,
        tactic,
        datasets: [],
        categories: [],
        kbEntries: [],
        liveHits: [],
      });
    }
    return tMap.get(techId)!;
  };

  for (const m of kbMappings) {
    const entry = ensureEntry(m.tactic, m.technique_id, m.technique_name);
    entry.kbEntries.push(m);
    if (!entry.datasets.includes(m.dataset)) entry.datasets.push(m.dataset);
    if (!entry.categories.includes(m.attack_category)) entry.categories.push(m.attack_category);
  }

  for (const lm of liveMappings) {
    const entry = ensureEntry(lm.tactic, lm.technique_id, lm.technique_name);
    entry.liveHits.push(lm);
  }

  const orderedTactics = [
    ...MITRE_TACTIC_ORDER.filter((t) => byTactic.has(t)),
    ...Array.from(byTactic.keys()).filter((t) => !MITRE_TACTIC_ORDER.includes(t)),
  ];

  return orderedTactics.map((tactic) => {
    const techniques = Array.from(byTactic.get(tactic)!.values()).sort((a, b) => {
      if (b.liveHits.length !== a.liveHits.length) return b.liveHits.length - a.liveHits.length;
      return a.technique_id.localeCompare(b.technique_id);
    });
    const liveHitCount = techniques.reduce((acc, t) => acc + t.liveHits.length, 0);
    return { tactic, techniques, liveHitCount };
  });
}

export function buildProtocolData(
  protocolCounts: Record<string, number> | undefined
): { name: string; value: number; pct: number }[] {
  if (!protocolCounts) return [];
  const entries = Object.entries(protocolCounts)
    .map(([name, val]) => ({ name, value: Number(val) || 0 }))
    .filter((x) => x.value > 0);
  const total = entries.reduce((sum, x) => sum + x.value, 0);
  return entries
    .map((x) => ({
      ...x,
      pct: total > 0 ? (x.value / total) * 100 : 0,
    }))
    .sort((a, b) => b.value - a.value);
}
