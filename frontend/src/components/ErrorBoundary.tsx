import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error?.message || 'Unexpected rendering error' };
  }

  componentDidCatch(error: Error): void {
    console.error('CyberPredict UI ErrorBoundary:', error);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="card" style={{ margin: 20 }}>
          <div className="notice notice-error">
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <div style={{ flex: 1 }}>
              <strong>View encountered a runtime error.</strong>
              <div className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                {this.state.message}
              </div>
              <button
                className="btn btn-sm"
                style={{ marginTop: 10 }}
                onClick={() => this.setState({ hasError: false, message: '' })}
              >
                <RotateCcw size={12} /> Reload View
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
