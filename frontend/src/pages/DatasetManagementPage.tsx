import React, { useCallback, useEffect, useState } from 'react';
import { Upload } from 'lucide-react';
import { api } from '../services/api';
import { fmtNum, fmtPct } from '../services/formatters';
import type { DatasetsResponse } from '../types/api';
import { ErrorState, LoadingState, NoticeBanner } from '../components/StateViews';

export const DatasetManagementPage: React.FC = () => {
  const [data, setData] = useState<DatasetsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [uploadMsg, setUploadMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [prepMsg, setPrepMsg] = useState<string | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    setErr(null);
    api
      .datasets()
      .then(setData)
      .catch((e) => setErr(e?.message || 'Unable to load dataset inventory'))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadMsg({ kind: 'ok', text: `Uploading ${file.name}...` });
    try {
      const res = await api.uploadDataset(file);
      setUploadMsg({
        kind: 'ok',
        text: `Uploaded ${res.summary.filename} (${fmtNum(res.summary.size_bytes)} B)`,
      });
      load();
    } catch (uploadErr: any) {
      setUploadMsg({ kind: 'err', text: `Upload failed: ${uploadErr.message}` });
    }
  };

  const checkPrep = async () => {
    try {
      const res = await api.preprocessStatus();
      setPrepMsg(
        `Ready: ${fmtNum(res.cicids_valid_rows)} CIC-IDS2017 flows → ${fmtNum(res.cicids_windows)} windows (peak RSS ${res.peak_rss_mb} MiB)`
      );
    } catch (prepErr: any) {
      setUploadMsg({ kind: 'err', text: prepErr?.message || 'Preprocess check failed' });
    }
  };

  if (loading) return <LoadingState message="Loading dataset inventory..." />;
  if (err) return <ErrorState title="Dataset inventory unavailable" message={err} onRetry={load} />;
  if (!data) return null;

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">Dataset Management &amp; Upload</div>
            <div className="card-sub">
              Original datasets remain read-only. Upload small CSV/PCAP/JSON files (&lt;50 MB) for schema inspection.
            </div>
          </div>
          <div className="controls-row">
            <button className="btn" onClick={checkPrep}>
              Verify Processed Status
            </button>
            <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
              <Upload size={13} /> Upload CSV / PCAP
              <input
                type="file"
                accept=".csv,.pcap,.pcapng,.json"
                onChange={handleUpload}
                style={{ display: 'none' }}
              />
            </label>
          </div>
        </div>
        {uploadMsg && (
          <div style={{ marginTop: 12 }}>
            <NoticeBanner variant={uploadMsg.kind === 'ok' ? 'ok' : 'error'}>
              {uploadMsg.text}
            </NoticeBanner>
          </div>
        )}
        {prepMsg && (
          <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent-blue)', marginTop: 10 }}>
            {prepMsg}
          </div>
        )}
      </div>

      {(data.datasets || []).map((ds) => (
        <div className="card" key={ds.id}>
          <div className="card-header">
            <div>
              <div className="card-title">{ds.name}</div>
              <div className="card-sub">{ds.role}</div>
            </div>
            <span className={ds.is_temporal_suitable ? 'badge badge-ok' : 'badge badge-warn'}>
              {ds.is_temporal_suitable
                ? 'Temporal Forecasting Suitable'
                : 'Static Detection ONLY (No Timestamps)'}
            </span>
          </div>

          {ds.ordering_warning && (
            <div style={{ marginBottom: 12 }}>
              <NoticeBanner variant="warn">{ds.ordering_warning}</NoticeBanner>
            </div>
          )}

          {ds.id === 'cicids2017' ? (
            <div className="stack-16">
              <div className="grid-4">
                <div className="kv-item">
                  <div className="kv-label">Valid Flows</div>
                  <div className="kv-val mono">{fmtNum(ds.valid_rows)}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Attack Rate</div>
                  <div className="kv-val mono">{fmtPct(ds.attack_rate)}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">1-Min Windows</div>
                  <div className="kv-val mono">{fmtNum(ds.window_count)}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Sessions</div>
                  <div className="kv-val mono">{ds.sessions?.length || 0}</div>
                </div>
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
                    {(ds.sessions || []).map((s) => (
                      <tr key={s.session_id}>
                        <td className="mono">{s.session_id}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{s.file}</td>
                        <td className="text-right mono">{fmtNum(s.valid_rows)}</td>
                        <td className="text-right mono">{fmtNum(s.attack_rows)}</td>
                        <td className="mono text-muted" style={{ fontSize: 11 }}>
                          {s.min_timestamp} → {s.max_timestamp}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="grid-3">
              <div className="kv-item">
                <div className="kv-label">Raw Rows</div>
                <div className="kv-val mono">{fmtNum(ds.raw_rows)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Duplicates Removed</div>
                <div className="kv-val mono">{fmtNum(ds.duplicates_removed)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Clean Static Rows</div>
                <div className="kv-val mono">{fmtNum(ds.clean_rows)}</div>
              </div>
            </div>
          )}
        </div>
      ))}
    </div>
  );
};
