import React, { useEffect, useState } from 'react';
import {
  Activity,
  BrainCircuit,
  Grid2x2,
  LayoutDashboard,
  type LucideIcon,
  Menu,
  Radio,
  RefreshCw,
  Settings,
  Shield,
  ShieldAlert,
  TrendingUp,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import { LiveDataProvider, useLiveData } from './context/LiveDataContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { OverviewPage } from './pages/OverviewPage';
import { LiveMonitorPage } from './pages/LiveMonitorPage';
import { TrafficAnalysisPage } from './pages/TrafficAnalysisPage';
import { DetectionPage } from './pages/DetectionPage';
import { MitrePage } from './pages/MitrePage';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { ForecastingPage } from './pages/ForecastingPage';
import { SettingsPage } from './pages/SettingsPage';
import { AdaptiveDefencePage } from './pages/AdaptiveDefencePage';
import { fmtTime } from './services/formatters';

interface NavItem {
  id: string;
  label: string;
  icon: LucideIcon;
  sub: string;
}

const NAV_GROUPS: { label: string; items: NavItem[] }[] = [
  {
    label: 'Monitoring',
    items: [
      { id: 'overview', label: 'Overview', icon: LayoutDashboard, sub: 'SOC command center & telemetry summary' },
      { id: 'live', label: 'Live Monitoring', icon: Radio, sub: 'Packet capture, alerts & real-time flows' },
      { id: 'traffic', label: 'Traffic Analysis', icon: Activity, sub: 'Protocol mix, flow features & CIC-IDS2017 history' },
    ],
  },
  {
    label: 'Detection & XAI',
    items: [
      { id: 'detection', label: 'Attack Detection', icon: ShieldAlert, sub: 'Rule-based alerts vs AI model predictions' },
      { id: 'mitre', label: 'MITRE ATT&CK', icon: Grid2x2, sub: 'Evidence-grounded tactics matrix & KB' },
      { id: 'explainability', label: 'Explainability', icon: BrainCircuit, sub: 'SHAP attributions & model saliency' },
    ],
  },
  {
    label: 'Adaptive Defence',
    items: [
      { id: 'intelligence', label: 'Attack Intelligence', icon: ShieldAlert, sub: 'Frequency, patterns, unknown detection & drift' },
      { id: 'learning', label: 'Autonomous Learning', icon: BrainCircuit, sub: 'Data collection, candidate training, registry & rollback' },
    ],
  },
  {
    label: 'Prediction & Ops',
    items: [
      { id: 'forecast', label: 'Forecasting', icon: TrendingUp, sub: 'Temporal risk forecasting, progression & benchmarks' },
      { id: 'settings', label: 'Settings', icon: Settings, sub: 'Lab config, rule thresholds, health & datasets' },
    ],
  },
];

const ALL_NAV_ITEMS = NAV_GROUPS.flatMap((g) => g.items);
const VALID_PAGES = new Set(ALL_NAV_ITEMS.map((i) => i.id));

function readHashPage(): string {
  const hash = window.location.hash.replace('#', '').trim().toLowerCase();
  return VALID_PAGES.has(hash) ? hash : 'overview';
}

const AppShell: React.FC = () => {
  const [page, setPage] = useState<string>(readHashPage);
  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const { snapshot, health, wsConnected, apiState, lastError, lastUpdated, refreshNow } = useLiveData();

  useEffect(() => {
    const onHash = () => setPage(readHashPage());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const navigate = (next: string) => {
    const safe = VALID_PAGES.has(next) ? next : 'overview';
    setPage(safe);
    setMenuOpen(false);
    if (window.location.hash !== `#${safe}`) {
      window.location.hash = safe;
    }
  };

  const activeNav = ALL_NAV_ITEMS.find((i) => i.id === page) || ALL_NAV_ITEMS[0];
  const running = Boolean(snapshot?.running);
  const activeAlerts = snapshot?.rule_detection?.active_alert_count || 0;

  const renderPage = () => {
    switch (page) {
      case 'overview':
        return <OverviewPage onNavigate={navigate} />;
      case 'live':
        return <LiveMonitorPage />;
      case 'traffic':
        return <TrafficAnalysisPage />;
      case 'detection':
        return <DetectionPage onNavigate={navigate} />;
      case 'mitre':
        return <MitrePage />;
      case 'explainability':
        return <ExplainabilityPage />;
      case 'forecast':
        return <ForecastingPage />;
      case 'intelligence':
        return <AdaptiveDefencePage initialTab="intelligence" />;
      case 'learning':
        return <AdaptiveDefencePage initialTab="learning" />;
      case 'settings':
        return <SettingsPage />;
      default:
        return <OverviewPage onNavigate={navigate} />;
    }
  };

  const apiBadge = () => {
    if (apiState === 'connected') {
      return (
        <span className="badge badge-cyan">
          <Wifi size={11} /> API · WS Live
        </span>
      );
    }
    if (apiState === 'degraded') {
      return (
        <span className="badge badge-warn">
          <Wifi size={11} /> API · REST Polling
        </span>
      );
    }
    if (apiState === 'offline') {
      return (
        <span className="badge badge-crit">
          <WifiOff size={11} /> API Offline
        </span>
      );
    }
    return <span className="badge badge-muted">Connecting...</span>;
  };

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${menuOpen ? 'open' : ''}`}
        onClick={() => setMenuOpen(false)}
      />

      <aside className={`sidebar ${menuOpen ? 'open' : ''}`} aria-label="Sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Shield size={18} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="brand-title">CyberPredict AI</div>
            <div className="brand-sub">SOC Monitoring Platform</div>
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
          {NAV_GROUPS.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-group-label">{group.label}</div>
              {group.items.map((item) => {
                const Icon = item.icon;
                const showAlertCount =
                  (item.id === 'live' || item.id === 'detection') && activeAlerts > 0;
                return (
                  <button
                    key={item.id}
                    className={`nav-item ${page === item.id ? 'active' : ''}`}
                    onClick={() => navigate(item.id)}
                    aria-current={page === item.id ? 'page' : undefined}
                  >
                    <Icon size={15} />
                    <span>{item.label}</span>
                    {showAlertCount && <span className="nav-badge">{activeAlerts}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: 'flex', alignItems: 'center', fontWeight: 600, color: 'var(--text-secondary)' }}>
            <span
              className={`status-dot ${
                running ? '' : apiState === 'offline' ? 'crit' : 'idle'
              }`}
            />
            {running ? `Capturing · ${snapshot?.interface}` : 'Monitor Idle'}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', fontSize: 11 }}>
            <span className={`status-dot ${wsConnected ? '' : apiState === 'offline' ? 'crit' : 'warn'}`} />
            {wsConnected ? 'WebSocket Stream Active' : apiState === 'offline' ? 'FastAPI Unreachable' : 'REST Fallback Mode'}
          </div>
          {snapshot?.target_ip && (
            <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
              Target: {snapshot.target_ip}
            </div>
          )}
          <div style={{ fontSize: 10.5 }}>
            {health ? `${health.device.toUpperCase()} · PyTorch ${health.torch}` : 'Local Offline API'}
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
            <div className="topbar-title-group">
              <h1 className="topbar-title">{activeNav.label}</h1>
              <span className="topbar-sub">{activeNav.sub}</span>
            </div>
          </div>

          <div className="topbar-meta">
            {lastUpdated && (
              <span className="mono text-muted hide-sm" style={{ fontSize: 11 }}>
                Sync {fmtTime(lastUpdated.toISOString())}
              </span>
            )}
            <span className={`badge hide-sm ${running ? 'badge-ok' : 'badge-muted'}`}>
              {running ? `LIVE · ${snapshot?.interface}` : 'IDLE'}
            </span>
            {apiBadge()}
            <button
              className="btn btn-sm"
              onClick={() => refreshNow()}
              title="Refresh API status"
              aria-label="Refresh API status"
            >
              <RefreshCw size={12} />
            </button>
          </div>
        </header>

        {apiState === 'offline' && (
          <div className="api-offline-strip" role="alert">
            <span>
              <strong>Backend API Disconnected:</strong> Unable to reach FastAPI at{' '}
              <code className="mono">/api</code>. Start the backend server to view real monitoring
              and ML data. {lastError ? `(${lastError})` : ''}
            </span>
            <button className="btn btn-sm" onClick={() => refreshNow()}>
              <RefreshCw size={12} /> Reconnect
            </button>
          </div>
        )}

        <main className="content">
          <ErrorBoundary key={page}>{renderPage()}</ErrorBoundary>
        </main>
      </div>
    </div>
  );
};

export const App: React.FC = () => (
  <LiveDataProvider>
    <AppShell />
  </LiveDataProvider>
);

export default App;
