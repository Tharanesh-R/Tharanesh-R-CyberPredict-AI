import React from 'react';
import { AlertTriangle, Inbox, Info, RefreshCw, ShieldCheck } from 'lucide-react';

export const LoadingState: React.FC<{ message?: string }> = ({ message = 'Loading data from FastAPI...' }) => (
  <div className="state-box" role="status" aria-live="polite">
    <RefreshCw size={18} style={{ color: 'var(--accent-blue)' }} />
    <div>{message}</div>
  </div>
);

export const EmptyState: React.FC<{
  title: string;
  description?: string;
  action?: React.ReactNode;
}> = ({ title, description, action }) => (
  <div className="state-box">
    <Inbox size={20} style={{ color: 'var(--text-muted)' }} />
    <div style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>{title}</div>
    {description && <div style={{ maxWidth: 460, fontSize: 12 }}>{description}</div>}
    {action && <div style={{ marginTop: 4 }}>{action}</div>}
  </div>
);

export const ErrorState: React.FC<{
  title?: string;
  message: string;
  onRetry?: () => void;
}> = ({ title = 'Unable to load backend data', message, onRetry }) => (
  <div className="notice notice-error" role="alert">
    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
    <div style={{ flex: 1, minWidth: 0 }}>
      <div style={{ fontWeight: 600 }}>{title}</div>
      <div className="mono" style={{ fontSize: 11.5, marginTop: 3, wordBreak: 'break-word' }}>
        {message}
      </div>
      {onRetry && (
        <button className="btn btn-sm" style={{ marginTop: 9 }} onClick={onRetry}>
          <RefreshCw size={12} /> Retry
        </button>
      )}
    </div>
  </div>
);

export const NoticeBanner: React.FC<{
  variant?: 'warn' | 'info' | 'error' | 'ok';
  children: React.ReactNode;
}> = ({ variant = 'info', children }) => {
  const cls =
    variant === 'error'
      ? 'notice notice-error'
      : variant === 'ok'
        ? 'notice notice-ok'
        : variant === 'warn'
          ? 'notice'
          : 'notice notice-info';
  const Icon =
    variant === 'ok' ? ShieldCheck : variant === 'info' ? Info : AlertTriangle;
  return (
    <div className={cls}>
      <Icon size={15} style={{ flexShrink: 0, marginTop: 2 }} />
      <div style={{ flex: 1, minWidth: 0 }}>{children}</div>
    </div>
  );
};
