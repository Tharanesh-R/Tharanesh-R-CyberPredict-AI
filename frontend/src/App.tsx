import React, { useEffect, useState } from 'react';
import {
  Activity,
  LayoutDashboard,
  Menu,
  Radio,
  Settings,
  Shield,
  ShieldAlert,
  TrendingUp,
  X,
} from 'lucide-react';
import { api } from './services/api';
import { OverviewPage } from './pages/OverviewPage';
import { LiveMonitorPage } from './pages/LiveMonitorPage';
import { TrafficAnalysisPage } from './pages/TrafficAnalysisPage';
import { DetectionPage } from './pages/DetectionPage';
import { ForecastingPage } from './pages/ForecastingPage';
import { SettingsPage } from './pages/SettingsPage';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'Live Monitoring', icon: Radio },
  { id: 'traffic', label: 'Traffic Analysis', icon: Activity },
  { id: 'detection', label: 'Attack Detection', icon: ShieldAlert },
  { id: 'forecast', label: 'Forecasting', icon: TrendingUp },
  { id: 'settings', label: 'Settings', icon: Settings },
];

const PAGE_TITLES: Record<string, string> = {
  overview: 'Overview',
  live: 'Live Monitoring',
  traffic: 'Traffic Analysis',
  detection: 'Attack Detection',
  forecast: 'Forecasting',
  settings: 'Settings',
};

export const App: React.FC = () => {
  const [page, setPage] = useState<string>('overview');
  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const [liveMeta, setLiveMeta] = useState<{ running: boolean; iface: string | null; targetIp: string | null }>({
    running: false,
    iface: null,
    targetIp: null,
  });

  useEffect(() => {
    let alive = true;
    const syncStatus = () => {
      api
        .liveStatus()
        .then((st) => {
          if (!alive) return;
          setLiveMeta({
            running: Boolean(st?.running),
            iface: st?.interface || null,
            targetIp: st?.target_ip || null,
          });
        })
        .catch(() => null);
    };
    syncStatus();
    const id = window.setInterval(syncStatus, 5000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  const navigate = (next: string) => {
    setPage(next);
    setMenuOpen(false);
  };

  const renderPage = () => {
    switch (page) {
      case 'overview':
        return <OverviewPage onNavigate={navigate} />;
      case 'live':
        return <LiveMonitorPage />;
      case 'traffic':
        return <TrafficAnalysisPage />;
      case 'detection':
        return <DetectionPage />;
      case 'forecast':
        return <ForecastingPage />;
      case 'settings':
        return <SettingsPage />;
      default:
        return <OverviewPage onNavigate={navigate} />;
    }
  };

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${menuOpen ? 'open' : ''}`}
        onClick={() => setMenuOpen(false)}
      />
      <aside className={`sidebar ${menuOpen ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <Shield size={17} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="brand-title">CyberPredict AI</div>
            <div className="brand-sub">Network Defence</div>
          </div>
          {menuOpen && (
            <button
              className="menu-toggle"
              style={{ display: 'inline-flex' }}
              onClick={() => setMenuOpen(false)}
              aria-label="Close navigation"
            >
              <X size={16} />
            </button>
          )}
        </div>
        <nav className="nav-section" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-item ${page === item.id ? 'active' : ''}`}
                onClick={() => navigate(item.id)}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
        <div className="sidebar-footer">
          <div style={{ display: 'flex', alignItems: 'center', fontWeight: 500, color: 'var(--text-secondary)' }}>
            <span className={`status-dot ${liveMeta.running ? '' : 'idle'}`} />
            {liveMeta.running ? `Live · ${liveMeta.iface}` : 'Monitor Idle'}
          </div>
          {liveMeta.targetIp && (
            <div className="mono" style={{ marginTop: 4, fontSize: 11 }}>
              Target: {liveMeta.targetIp}
            </div>
          )}
          <div style={{ marginTop: 6, fontSize: 11 }}>
            Offline Local API · CPU Mode
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="menu-toggle"
              onClick={() => setMenuOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={17} />
            </button>
            <h1 className="topbar-title">{PAGE_TITLES[page] || 'CyberPredict AI'}</h1>
          </div>
          <div className="topbar-meta">
            <span className={liveMeta.running ? 'badge badge-ok' : 'badge badge-muted'}>
              {liveMeta.running ? `Capturing ${liveMeta.iface}` : 'Monitoring Idle'}
            </span>
            <span className="badge badge-cyan">Local Offline</span>
          </div>
        </header>
        <main className="content">{renderPage()}</main>
      </div>
    </div>
  );
};

export default App;
