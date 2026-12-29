import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import type { HealthResponse, LiveMitreResponse, LiveStatusSnapshot } from '../types/api';

export type ApiConnectionState = 'connected' | 'degraded' | 'offline' | 'connecting';

interface LiveDataContextValue {
  snapshot: LiveStatusSnapshot | null;
  setSnapshot: React.Dispatch<React.SetStateAction<LiveStatusSnapshot | null>>;
  health: HealthResponse | null;
  liveMitre: LiveMitreResponse | null;
  wsConnected: boolean;
  apiState: ApiConnectionState;
  lastError: string | null;
  lastUpdated: Date | null;
  refreshNow: () => Promise<void>;
}

const LiveDataContext = createContext<LiveDataContextValue | null>(null);

export const LiveDataProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [snapshot, setSnapshot] = useState<LiveStatusSnapshot | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [liveMitre, setLiveMitre] = useState<LiveMitreResponse | null>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [apiState, setApiState] = useState<ApiConnectionState>('connecting');
  const [lastError, setLastError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const wsConnectedRef = useRef<boolean>(false);
  wsConnectedRef.current = wsConnected;

  const refreshHealthAndMitre = useCallback(async () => {
    const [hRes, mRes] = await Promise.allSettled([api.health(), api.liveMitre()]);
    if (hRes.status === 'fulfilled') {
      setHealth(hRes.value);
      setApiState(wsConnectedRef.current ? 'connected' : 'degraded');
      setLastError(null);
    } else {
      setHealth(null);
      setApiState('offline');
      setLastError(hRes.reason?.message || 'FastAPI backend is unreachable');
    }
    if (mRes.status === 'fulfilled') {
      setLiveMitre(mRes.value);
    }
  }, []);

  const refreshStatusRest = useCallback(async () => {
    try {
      const snap = await api.liveStatus();
      setSnapshot(snap);
      setLastUpdated(new Date());
      setLastError(null);
      setApiState((prev) => (prev === 'connected' ? 'connected' : 'degraded'));
    } catch (err: any) {
      setLastError(err?.message || 'Failed to fetch live status');
      setApiState('offline');
    }
  }, []);

  const refreshNow = useCallback(async () => {
    await Promise.all([refreshStatusRest(), refreshHealthAndMitre()]);
  }, [refreshStatusRest, refreshHealthAndMitre]);

  // Initial fetch + periodic health & MITRE sync (every 10s, REST fallback every 4s if WS down)
  useEffect(() => {
    refreshNow();
    const healthTimer = window.setInterval(refreshHealthAndMitre, 10000);
    const fallbackTimer = window.setInterval(() => {
      if (!wsConnectedRef.current) {
        refreshStatusRest();
      }
    }, 4000);
    return () => {
      window.clearInterval(healthTimer);
      window.clearInterval(fallbackTimer);
    };
  }, [refreshNow, refreshHealthAndMitre, refreshStatusRest]);

  // Single shared WebSocket connection across the entire application
  useEffect(() => {
    let alive = true;
    let reconnectTimer: number | null = null;
    let attempts = 0;

    const connect = () => {
      if (!alive) return;
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      let ws: WebSocket;
      try {
        ws = new WebSocket(`${proto}://${window.location.host}/api/live/ws`);
      } catch {
        setWsConnected(false);
        reconnectTimer = window.setTimeout(connect, 4000);
        return;
      }
      wsRef.current = ws;

      ws.onopen = () => {
        if (!alive) return;
        attempts = 0;
        setWsConnected(true);
        setApiState('connected');
        setLastError(null);
      };

      ws.onmessage = (ev) => {
        if (!alive) return;
        try {
          const data = JSON.parse(ev.data) as LiveStatusSnapshot;
          setSnapshot(data);
          setLastUpdated(new Date());
          setApiState('connected');
        } catch {
          // ignore malformed frame
        }
      };

      ws.onerror = () => {
        if (!alive) return;
        setWsConnected(false);
      };

      ws.onclose = () => {
        if (!alive) return;
        setWsConnected(false);
        setApiState((prev) => (prev === 'offline' ? 'offline' : 'degraded'));
        attempts = Math.min(attempts + 1, 5);
        const delay = Math.min(2000 * attempts, 10000);
        reconnectTimer = window.setTimeout(connect, delay);
      };
    };

    connect();
    return () => {
      alive = false;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  return (
    <LiveDataContext.Provider
      value={{
        snapshot,
        setSnapshot,
        health,
        liveMitre,
        wsConnected,
        apiState,
        lastError,
        lastUpdated,
        refreshNow,
      }}
    >
      {children}
    </LiveDataContext.Provider>
  );
};

export function useLiveData(): LiveDataContextValue {
  const ctx = useContext(LiveDataContext);
  if (!ctx) {
    throw new Error('useLiveData must be used inside <LiveDataProvider>');
  }
  return ctx;
}
