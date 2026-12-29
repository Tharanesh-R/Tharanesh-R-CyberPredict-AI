export function fmtNum(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtRatio(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${v.toFixed(digits)}%`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function fmtUptime(seconds: number | null | undefined): string {
  if (!seconds || seconds <= 0) return '0s';
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m ${rem}s`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

export function shortTs(ts: string | null | undefined): string {
  if (!ts) return '—';
  return ts.replace('T', ' ').slice(5, 16);
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(11, 19) || iso;
  return d.toLocaleTimeString([], { hour12: false });
}

export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  return iso.replace('T', ' ').slice(0, 19);
}

export function maskIp(ip: string | null | undefined, enabled: boolean): string {
  if (!ip) return '—';
  if (!enabled) return ip;
  if (ip.includes(':')) {
    const parts = ip.split(':');
    return `${parts.slice(0, 2).join(':')}:•••`;
  }
  const parts = ip.split('.');
  if (parts.length === 4) return `${parts[0]}.${parts[1]}.•••.•••`;
  return ip;
}

export function portLabel(port: number): string {
  const known: Record<number, string> = {
    21: 'FTP',
    22: 'SSH',
    23: 'Telnet',
    25: 'SMTP',
    53: 'DNS',
    80: 'HTTP',
    123: 'NTP',
    443: 'HTTPS',
    445: 'SMB',
    3306: 'MySQL',
    3389: 'RDP',
    5432: 'Postgres',
    8080: 'HTTP-Alt',
    8443: 'HTTPS-Alt',
  };
  return known[port] ? `${port} (${known[port]})` : String(port);
}

export function protocolName(proto: number | string): string {
  if (typeof proto === 'string') return proto;
  switch (proto) {
    case 6:
      return 'TCP';
    case 17:
      return 'UDP';
    case 1:
      return 'ICMP';
    case 58:
      return 'ICMPv6';
    default:
      return String(proto);
  }
}

export function riskBadgeClass(level: string | null | undefined): string {
  switch ((level || '').toUpperCase()) {
    case 'CRITICAL':
      return 'badge badge-crit';
    case 'HIGH':
      return 'badge badge-high';
    case 'ELEVATED':
    case 'MEDIUM':
      return 'badge badge-warn';
    default:
      return 'badge badge-ok';
  }
}

export function severityBadgeClass(sev: string | null | undefined): string {
  switch ((sev || '').toUpperCase()) {
    case 'CRITICAL':
      return 'badge badge-crit';
    case 'HIGH':
      return 'badge badge-high';
    case 'MEDIUM':
      return 'badge badge-warn';
    case 'LOW':
      return 'badge badge-info';
    default:
      return 'badge badge-muted';
  }
}

export const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: '#ef4444',
  HIGH: '#f97316',
  MEDIUM: '#f59e0b',
  LOW: '#38bdf8',
};

export const PROTOCOL_COLORS: Record<string, string> = {
  TCP: '#38bdf8',
  UDP: '#818cf8',
  ICMP: '#f59e0b',
  OTHER: '#64748b',
};
