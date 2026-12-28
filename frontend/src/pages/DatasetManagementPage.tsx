import React, { useEffect, useState } from 'react';
import { Upload } from 'lucide-react';
import { api, fmtNum, fmtPct } from '../services/api';

export const DatasetManagementPage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [prepMsg, setPrepMsg] = useState<string | null>(null);

  const load = () => api.datasets().then(setData);
  useEffect(() => {
    load();
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadMsg('Uploading and inspecting...');
    try {
      const res = await api.uploadDataset(file);
      setUploadMsg(`Uploaded ${res.summary.filename} (${fmtNum(res.summary.size_bytes)} B)`);
      load();
    } catch (err: any) {
      setUploadMsg(`Upload failed: ${err.message}`);
    }
  };

  const checkPrep = async () => {
    const res = await api.preprocessStatus();
    setPrepMsg(`Ready: ${fmtNum(res.cicids_valid_rows)} CIC-IDS2017 flows → ${fmtNum(res.cicids_windows)} windows (peak RSS ${res.peak_rss_mb} MiB)`);
  };

  if (!data) return <div className="state-box">Loading dataset inventory...</div>;

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">Dataset Management &amp; Upload</div>
            <div className="card-sub">Original datasets remain read-only. Upload small CSV/PCAP files (&lt;50 MB) for schema inspection.</div>
          </div>
          <div className="controls-row">
            <button className="btn" onClick={checkPrep}>Verify Processed Status</button>
            <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
              <Upload size={13} /> Upload CSV / PCAP
              <input type="file" accept=".csv,.pcap,.pcapng,.json" onChange={handleUpload} style={{ display: 'none' }} />
            </label>
          </div>
        </div>
        {(uploadMsg || prepMsg) && (
          <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent-cyan)', marginTop: 10 }}>
            {uploadMsg || prepMsg}
          </div>
        )}
      </div>

      {(data.datasets || []).map((ds: any) => (
        <div className="card" key={ds.id}>
          <div className="card-header">
            <div>
              <div className="card-title">{ds.name}</div>
              <div className="card-sub">{ds.role}</div>
            </div>
            <span className={ds.is_temporal_suitable ? 'badge badge-ok' : 'badge badge-warn'}>
              {ds.is_temporal_suitable ? 'Temporal Forecasting Suitable' : 'Static Detection ONLY (No Timestamps)'}
            </span>
          </div>

          {ds.ordering_warning && (
            <div className="notice" style={{ marginBottom: 12 }}>
              <div>{ds.ordering_warning}</div>
            </div>
          )}

          {ds.id === 'cicids2017' ? (
            <div className="stack-16">
              <div className="grid-4">
                <div><div className="kpi-label">Valid Flows</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(ds.valid_rows)}</div></div>
                <div><div className="kpi-label">Attack Rate</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtPct(ds.attack_rate)}</div></div>
                <div><div className="kpi-label">1-Min Windows</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(ds.window_count)}</div></div>
                <div><div className="kpi-label">Sessions</div><div className="kpi-value" style={{ fontSize: 20 }}>{ds.sessions?.length || 0}</div></div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Session File</th>
                      <th className="text-right">Valid Rows</th>
                      <th className="text-right">Attack Rows</th>
                      <th>Time Span</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(ds.sessions || []).map((s: any) => (
                      <tr key={s.session_id}>
                        <td className="mono">{s.session_id}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{s.file}</td>
                        <td className="text-right mono">{fmtNum(s.valid_rows)}</td>
                        <td className="text-right mono">{fmtNum(s.attack_rows)}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{s.min_timestamp} → {s.max_timestamp}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="grid-3">
              <div><div className="kpi-label">Raw Rows</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(ds.raw_rows)}</div></div>
              <div><div className="kpi-label">Duplicates Removed</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(ds.duplicates_removed)}</div></div>
              <div><div className="kpi-label">Clean Static Rows</div><div className="kpi-value" style={{ fontSize: 20 }}>{fmtNum(ds.clean_rows)}</div></div>
            </div>
          )}
        </div>
      ))}
    </div>
  );
};
