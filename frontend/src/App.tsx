import { Component, Suspense, lazy, useCallback, useEffect, useState } from 'react';
import type { ErrorInfo, ReactNode } from 'react';
import { BarChart3, Cpu, Microscope, RefreshCw, AlertTriangle } from 'lucide-react';
import { Button, Card, SegmentedControl, Skeleton, StatusBadge } from './components';
import { InspectorWorkbench } from './features/inspector';
import { getHealth } from './lib/api';
import type { HealthResponse, InspectorTarget } from './types/api';

const BenchmarkExplorer = lazy(() => import('./features/benchmarks/BenchmarkExplorer'));

type ActiveView = 'inspector' | 'benchmarks';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class ViewErrorBoundary extends Component<{ children: ReactNode; viewKey: string }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message || 'Unexpected rendering error' };
  }

  componentDidUpdate(prevProps: { viewKey: string }) {
    if (prevProps.viewKey !== this.props.viewKey && this.state.hasError) {
      this.setState({ hasError: false, message: '' });
    }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Error UI handles recovery without noisy console logs
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="mx-auto max-w-[720px] p-8">
          <Card padding="md" className="flex flex-col gap-3">
            <div className="flex items-center gap-2 text-[var(--status-anomaly)]">
              <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <h2 className="text-[15px] font-semibold">View failed to render</h2>
            </div>
            <p className="text-[13px] text-[var(--ink-secondary)]">{this.state.message}</p>
            <div>
              <Button
                variant="secondary"
                size="sm"
                leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
                onClick={() => this.setState({ hasError: false, message: '' })}
              >
                Retry view
              </Button>
            </div>
          </Card>
        </div>
      );
    }
    return this.props.children;
  }
}

function BenchmarkSkeleton() {
  return (
    <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-4 p-4 sm:p-6">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Skeleton height={84} />
        <Skeleton height={84} />
        <Skeleton height={84} />
        <Skeleton height={84} />
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Skeleton height={340} />
        <Skeleton height={340} />
      </div>
      <Skeleton height={320} />
      <Skeleton height={420} />
    </div>
  );
}

export function App() {
  const [activeView, setActiveView] = useState<ActiveView>('inspector');
  const [pendingTarget, setPendingTarget] = useState<InspectorTarget | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setHealthError(true);
      });
    return () => controller.abort();
  }, []);

  const handleInspectCategory = useCallback((datasetKey: string, category: string) => {
    setPendingTarget({ datasetKey, category });
    setActiveView('inspector');
  }, []);

  const handleTargetConsumed = useCallback(() => {
    setPendingTarget(null);
  }, []);

  const deviceLabel = health
    ? `${health.cuda_available ? 'CUDA' : health.device.toUpperCase()} · ${health.v3_checkpoint_count} v3 ckpt`
    : healthError
      ? 'API offline'
      : 'Connecting…';

  return (
    <div className="flex min-h-screen flex-col bg-[var(--surface-ground)] text-[var(--ink-primary)]">
      <header className="sticky top-0 z-30 flex min-h-[52px] flex-wrap items-center justify-between gap-3 border-b border-[var(--surface-shell-deep)] bg-[var(--surface-shell)] px-4 py-2 text-[var(--ink-on-shell)] sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden="true"
            className="inline-flex h-5 w-5 items-center justify-center rounded-[3px] border border-[#4b83f0]/60 bg-[#2251a8]"
          >
            <span className="h-2 w-2 rounded-[1px] bg-white" />
          </span>
          <h1 className="text-[15px] font-semibold tracking-[-0.015em] text-white">
            WaveMem-FSAD
          </h1>
          <span className="hidden text-[12px] text-[var(--ink-on-shell-muted)] md:inline">
            Optical Defect Workbench
          </span>
        </div>

        <nav aria-label="Primary workspace views" className="order-3 w-full sm:order-2 sm:w-auto">
          <SegmentedControl<ActiveView>
            ariaLabel="Workspace view"
            tone="shell"
            size="sm"
            value={activeView}
            onChange={setActiveView}
            className="w-full sm:w-auto"
            options={[
              {
                value: 'inspector',
                label: 'Inspector Workbench',
                icon: <Microscope className="h-3.5 w-3.5" aria-hidden="true" />,
              },
              {
                value: 'benchmarks',
                label: 'Benchmark Explorer',
                icon: <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />,
              },
            ]}
          />
        </nav>

        <div className="order-2 flex items-center gap-2 sm:order-3">
          <StatusBadge
            tone={healthError ? 'anomaly' : 'shell'}
            mono
            icon={<Cpu className="h-3 w-3" aria-hidden="true" />}
          >
            {deviceLabel}
          </StatusBadge>
        </div>
      </header>

      <main className="flex-1 min-w-0">
        <ViewErrorBoundary viewKey={activeView}>
          {activeView === 'inspector' ? (
            <InspectorWorkbench
              initialTarget={pendingTarget}
              onTargetConsumed={handleTargetConsumed}
            />
          ) : (
            <Suspense fallback={<BenchmarkSkeleton />}>
              <BenchmarkExplorer onInspectCategory={handleInspectCategory} />
            </Suspense>
          )}
        </ViewErrorBoundary>
      </main>
    </div>
  );
}

export default App;
