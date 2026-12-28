import React, { useEffect, useState } from 'react';
import { api } from '../services/api';

export const MitrePage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [liveMitre, setLiveMitre] = useState<any>(null);
  const [dsFilter, setDsFilter] = useState<string>('');

  useEffect(() => {
    api.mitreAll().then(setData);
    api.liveMitre().then(setLiveMitre).catch(() => null);
  }, []);

  if (!data) return <div className="state-box">Loading offline MITRE ATT&amp;CK knowledge base...</div>;

  const rows = (data.mappings || []).filter((m: any) => !dsFilter || m.dataset === dsFilter);

  return (
    <div className="stack-16">
      <div className="notice notice-info">
        <div>
          <strong>Evidence-First Rule:</strong> CyberPredict AI never assigns MITRE ATT&amp;CK techniques blindly.
          Mappings require predicted attack probability ≥ 20% and cite exact network indicators plus honest limitations.
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Live Evidence-Grounded Technique Mappings (RULE_BASED Alerts)</div>
            <div className="card-sub">{liveMitre?.note || 'Mappings only appear when live alerts contain supporting evidence.'}</div>
          </div>
          <span className="badge badge-warn">{liveMitre?.total_mappings || 0} Live</span>
        </div>
        {!liveMitre || (liveMitre.mappings || []).length === 0 ? (
          <div className="state-box" style={{ padding: 18 }}>
            No live alerts currently meet evidence requirements for MITRE ATT&amp;CK mapping.
          </div>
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
                {liveMitre.mappings.map((m: any) => (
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
                      <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)', marginTop: 2 }}>
                        {(m.evidence || []).join(' · ')}
                      </div>
                    </td>
                    <td style={{ fontSize: 11, color: 'var(--text-secondary)' }}>{m.limitations}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">{data.version}</div>
            <div className="card-sub">{rows.length} supported attack-category mappings available offline</div>
          </div>
          <select className="select" value={dsFilter} onChange={(e) => setDsFilter(e.target.value)}>
            <option value="">All Datasets</option>
            <option value="CIC-IDS2017">CIC-IDS2017 (Temporal + Detection)</option>
            <option value="ToN-IoT">ToN-IoT (Static Only)</option>
          </select>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Technique ID</th>
                <th>Technique Name</th>
                <th>Tactic</th>
                <th>Attack Category</th>
                <th>Dataset</th>
                <th>Supporting Network Indicators</th>
                <th>Limitations</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((m: any, i: number) => (
                <tr key={`${m.dataset}-${m.attack_category}-${i}`}>
                  <td><span className="badge badge-violet">{m.technique_id}</span></td>
                  <td style={{ fontWeight: 600 }}>{m.technique_name}</td>
                  <td>{m.tactic}</td>
                  <td className="mono" style={{ fontSize: 11.5 }}>{m.attack_category}</td>
                  <td>
                    <span className={m.dataset === 'CIC-IDS2017' ? 'badge badge-cyan' : 'badge badge-muted'}>
                      {m.dataset}
                    </span>
                  </td>
                  <td style={{ fontSize: 11.5 }}>
                    {(m.required_indicators || []).map((ind: string, j: number) => (
                      <div key={j}>• {ind}</div>
                    ))}
                  </td>
                  <td style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{m.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
