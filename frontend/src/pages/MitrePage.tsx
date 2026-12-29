import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Search, X } from 'lucide-react';
import { useLiveData } from '../context/LiveDataContext';
import { api } from '../services/api';
import { buildMitreMatrix, type MitreMatrixTechnique } from '../services/analytics';
import type { MitreAllResponse } from '../types/api';
import { KpiCard } from '../components/KpiCard';
import { EmptyState, ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';

export const MitrePage: React.FC = () => {
  const { liveMitre } = useLiveData();
  const [kb, setKb] = useState<MitreAllResponse | null>(null);
  const [kbErr, setKbErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [dsFilter, setDsFilter] = useState<string>('');
  const [tacticFilter, setTacticFilter] = useState<string>('');
  const [search, setSearch] = useState<string>('');
  const [liveOnly, setLiveOnly] = useState<boolean>(false);
  const [selectedTech, setSelectedTech] = useState<MitreMatrixTechnique | null>(null);

  const loadKb = useCallback(() => {
    setLoading(true);
    setKbErr(null);
    api
      .mitreAll()
      .then(setKb)
      .catch((e) => setKbErr(e?.message || 'Failed to load MITRE ATT&CK knowledge base'))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadKb();
  }, [loadKb]);

  const liveMappings = liveMitre?.mappings || [];

  const filteredKbRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (kb?.mappings || []).filter((m) => {
      if (dsFilter && m.dataset !== dsFilter) return false;
      if (tacticFilter && m.tactic !== tacticFilter) return false;
      if (q) {
        const hay = `${m.technique_id} ${m.technique_name} ${m.tactic} ${m.attack_category}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [kb, dsFilter, tacticFilter, search]);

  const matrixCols = useMemo(() => {
    const cols = buildMitreMatrix(filteredKbRows, liveMappings);
    if (!liveOnly) return cols;
    return cols
      .map((c) => ({
        ...c,
        techniques: c.techniques.filter((t) => t.liveHits.length > 0),
      }))
      .filter((c) => c.techniques.length > 0);
  }, [filteredKbRows, liveMappings, liveOnly]);

  const allTactics = useMemo(() => {
    const set = new Set<string>();
    (kb?.mappings || []).forEach((m) => set.add(m.tactic));
    liveMappings.forEach((m) => set.add(m.tactic));
    return Array.from(set).sort();
  }, [kb, liveMappings]);

  const uniqueTechCount = useMemo(() => {
    const ids = new Set<string>();
    (kb?.mappings || []).forEach((m) => ids.add(m.technique_id));
    return ids.size;
  }, [kb]);

  const liveUniqueTechCount = useMemo(() => {
    const ids = new Set<string>();
    liveMappings.forEach((m) => ids.add(m.technique_id));
    return ids.size;
  }, [liveMappings]);

  if (loading) return <LoadingState message="Loading offline MITRE ATT&CK knowledge base..." />;
  if (kbErr) return <ErrorState title="MITRE ATT&CK KB unavailable" message={kbErr} onRetry={loadKb} />;

  return (
    <div className="stack-16">
      <NoticeBanner variant="info">
        <strong>Evidence-First Mapping:</strong> CyberPredict AI never assigns MITRE ATT&amp;CK
        techniques blindly. Dataset mappings require predicted attack probability ≥ 20%, and live
        mappings reflect <em>candidate behavioral similarities</em> from RULE_BASED alerts only —
        never proof of malicious intent.
      </NoticeBanner>

      {/* Summary KPIs */}
      <div className="grid-4">
        <KpiCard
          label="Live Matched Techniques"
          value={liveUniqueTechCount}
          valueColor={liveUniqueTechCount > 0 ? 'var(--status-crit)' : undefined}
          foot={`${liveMappings.length} live alert mapping(s)`}
          tone={liveUniqueTechCount > 0 ? 'crit' : 'ok'}
        />
        <KpiCard
          label="KB Techniques Covered"
          value={uniqueTechCount}
          valueColor="var(--accent-blue)"
          foot={`${kb?.total_mappings || 0} category→technique rules`}
          tone="blue"
        />
        <KpiCard
          label="Tactics Mapped"
          value={allTactics.length}
          foot="Enterprise ATT&CK v15 subset"
        />
        <KpiCard
          label="Datasets Supported"
          value="2"
          foot="CIC-IDS2017 · ToN-IoT (static only)"
        />
      </div>

      {/* Filters */}
      <div className="card">
        <div className="controls-row">
          <div className="input-icon-wrap">
            <Search size={14} />
            <input
              className="input"
              placeholder="Search technique ID (T1046), name, tactic, attack..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Search MITRE techniques"
            />
          </div>
          <select
            className="select"
            value={tacticFilter}
            onChange={(e) => setTacticFilter(e.target.value)}
            aria-label="Filter by tactic"
          >
            <option value="">All Tactics</option>
            {allTactics.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <select
            className="select"
            value={dsFilter}
            onChange={(e) => setDsFilter(e.target.value)}
            aria-label="Filter by dataset"
          >
            <option value="">All Datasets</option>
            <option value="CIC-IDS2017">CIC-IDS2017</option>
            <option value="ToN-IoT">ToN-IoT (Static Only)</option>
          </select>
          <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={liveOnly}
              onChange={(e) => setLiveOnly(e.target.checked)}
            />
            Live Hits Only
          </label>
        </div>
      </div>

      {/* Interactive MITRE ATT&CK Tactics Matrix */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              MITRE ATT&amp;CK Enterprise Tactics Matrix
            </div>
            <div className="card-sub">
              {kb?.version} · Red-highlighted cells indicate active live RULE_BASED alert evidence. Click any technique to inspect details.
            </div>
          </div>
          <div className="controls-row">
            <span className="badge badge-crit">Live Evidence Hit</span>
            <span className="badge badge-cyan">KB Coverage</span>
          </div>
        </div>

        {matrixCols.length === 0 ? (
          <EmptyState
            title="No techniques match the active filter"
            description="Disable 'Live Hits Only' or clear search criteria to view the full offline tactics matrix."
          />
        ) : (
          <div className="mitre-matrix">
            {matrixCols.map((col) => (
              <div className="mitre-col" key={col.tactic}>
                <div className={`mitre-col-head ${col.liveHitCount > 0 ? 'has-live' : ''}`}>
                  <div className="mitre-col-title">{col.tactic}</div>
                  <div className="mitre-col-meta">
                    {col.techniques.length} tech
                    {col.liveHitCount > 0 ? ` · ${col.liveHitCount} live` : ''}
                  </div>
                </div>
                {col.techniques.map((tech) => {
                  const isLive = tech.liveHits.length > 0;
                  const isSel =
                    selectedTech?.technique_id === tech.technique_id &&
                    selectedTech?.tactic === tech.tactic;
                  return (
                    <button
                      key={`${col.tactic}-${tech.technique_id}`}
                      className={`mitre-cell ${isLive ? 'live-hit' : ''} ${isSel ? 'selected' : ''}`}
                      onClick={() => setSelectedTech(tech)}
                    >
                      <div className="mitre-cell-id">
                        <span>{tech.technique_id}</span>
                        {isLive && (
                          <span className="badge badge-crit" style={{ padding: '0px 5px', fontSize: 9.5 }}>
                            {tech.liveHits.length} LIVE
                          </span>
                        )}
                      </div>
                      <div className="mitre-cell-name">{tech.technique_name}</div>
                      {tech.datasets.length > 0 && (
                        <div className="mitre-cell-tags">
                          {tech.datasets.map((d) => (
                            <span key={d} className="mitre-tag">
                              {d === 'CIC-IDS2017' ? 'CIC' : 'ToN'}
                            </span>
                          ))}
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Selected Technique Inspector */}
      {selectedTech && (
        <div className="card card-accent">
          <div className="card-header">
            <div>
              <div className="card-title">
                <span className="badge badge-violet">{selectedTech.technique_id}</span>
                {selectedTech.technique_name}
                <span className="badge badge-muted">{selectedTech.tactic}</span>
              </div>
              <div className="card-sub">
                {selectedTech.liveHits.length} live alert match(es) · {selectedTech.kbEntries.length} KB rule(s)
              </div>
            </div>
            <button className="btn btn-sm" onClick={() => setSelectedTech(null)}>
              <X size={13} /> Close
            </button>
          </div>

          {selectedTech.liveHits.length > 0 && (
            <div className="stack-12" style={{ marginBottom: 14 }}>
              <div className="kpi-label" style={{ color: '#f87171' }}>Live Alert Evidence</div>
              {selectedTech.liveHits.map((h) => (
                <div key={`${h.alert_id}-${h.technique_id}`} className="kv-item">
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <span className="mono" style={{ fontWeight: 700 }}>{h.alert_id}</span>
                    <span className="badge badge-warn">{h.detection_category}</span>
                    <span className="badge badge-cyan">{h.confidence_level}</span>
                    <span className="mono text-muted" style={{ fontSize: 11.5 }}>
                      {h.source_ip} → {h.destination_ip}
                    </span>
                  </div>
                  <div style={{ fontSize: 12.5, marginTop: 6 }}>{h.explanation}</div>
                  <div className="mono text-muted" style={{ fontSize: 11, marginTop: 4 }}>
                    {h.evidence.join(' · ')}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--status-warn)', marginTop: 4 }}>
                    <strong>Limitation:</strong> {h.limitations}
                  </div>
                </div>
              ))}
            </div>
          )}

          {selectedTech.kbEntries.length > 0 && (
            <div className="grid-2">
              {selectedTech.kbEntries.map((entry, idx) => (
                <div key={`${entry.dataset}-${entry.attack_category}-${idx}`} className="kv-item">
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                    <span className={entry.dataset === 'CIC-IDS2017' ? 'badge badge-cyan' : 'badge badge-muted'}>
                      {entry.dataset}
                    </span>
                    <span className="mono" style={{ fontSize: 12, fontWeight: 600 }}>
                      {entry.attack_category}
                    </span>
                  </div>
                  <div className="field-label" style={{ marginTop: 8 }}>Required Indicators</div>
                  <ul style={{ paddingLeft: 18, fontSize: 12, color: 'var(--text-secondary)', marginTop: 3 }}>
                    {entry.required_indicators.map((ind, j) => (
                      <li key={j}>{ind}</li>
                    ))}
                  </ul>
                  <div style={{ fontSize: 11.5, color: 'var(--status-warn)', marginTop: 6 }}>
                    <strong>Limitations:</strong> {entry.limitations}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Live Mappings Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              Live Evidence-Grounded Mappings (RULE_BASED)
            </div>
            <div className="card-sub">
              {liveMitre?.note || 'Mappings only appear when live alerts contain supporting evidence.'}
            </div>
          </div>
          <span className="badge badge-warn">{liveMappings.length} Live</span>
        </div>
        {liveMappings.length === 0 ? (
          <EmptyState
            title="No live alerts meet MITRE mapping thresholds"
            description="When Tharanesh's rule engine records qualifying suspicious patterns (e.g. TCP_PORT_SCAN ≥5 ports), evidence-backed candidate mappings appear here."
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Alert ID</th>
                  <th>Technique</th>
                  <th>Tactic</th>
                  <th>Confidence</th>
                  <th>Source → Dest</th>
                  <th>Explanation &amp; Evidence</th>
                  <th>Limitations</th>
                </tr>
              </thead>
              <tbody>
                {liveMappings.map((m) => (
                  <tr key={`${m.alert_id}-${m.technique_id}`}>
                    <td className="mono">{m.alert_id}</td>
                    <td>
                      <span className="badge badge-violet">{m.technique_id}</span>
                      <div style={{ fontSize: 11.5, marginTop: 3 }}>{m.technique_name}</div>
                    </td>
                    <td>{m.tactic}</td>
                    <td className="mono">{m.confidence_level}</td>
                    <td className="mono" style={{ fontSize: 11 }}>{m.source_ip} → {m.destination_ip}</td>
                    <td style={{ fontSize: 11.5 }}>
                      <div>{m.explanation}</div>
                      <div className="mono text-muted" style={{ fontSize: 10.5, marginTop: 2 }}>
                        {m.evidence.join(' · ')}
                      </div>
                    </td>
                    <td className="text-secondary" style={{ fontSize: 11 }}>{m.limitations}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Offline KB Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Full Offline Mapping Catalog ({filteredKbRows.length} entries)</div>
            <div className="card-sub">Required network indicators and documented limitations per dataset</div>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Technique</th>
                <th>Tactic</th>
                <th>Attack Category</th>
                <th>Dataset</th>
                <th>Supporting Indicators</th>
                <th>Limitations</th>
              </tr>
            </thead>
            <tbody>
              {filteredKbRows.map((m, i) => (
                <tr key={`${m.dataset}-${m.attack_category}-${i}`}>
                  <td>
                    <span className="badge badge-violet">{m.technique_id}</span>
                    <div style={{ fontSize: 11.5, marginTop: 3, fontWeight: 500 }}>{m.technique_name}</div>
                  </td>
                  <td>{m.tactic}</td>
                  <td className="mono" style={{ fontSize: 11.5 }}>{m.attack_category}</td>
                  <td>
                    <span className={m.dataset === 'CIC-IDS2017' ? 'badge badge-cyan' : 'badge badge-muted'}>
                      {m.dataset}
                    </span>
                  </td>
                  <td style={{ fontSize: 11.5 }}>
                    {m.required_indicators.map((ind, j) => (
                      <div key={j}>• {ind}</div>
                    ))}
                  </td>
                  <td className="text-secondary" style={{ fontSize: 11.5 }}>{m.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
