import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, AlertCircle, Cpu, Database, RefreshCw, ShieldCheck } from 'lucide-react';
import { Button, Card, SegmentedControl, Skeleton, StatusBadge } from '../../components';
import {
  getAblations,
  getCategoryBenchmarks,
  getPareto,
  getRobustness,
} from '../../lib/api';
import type {
  AblationRow,
  CategoryBenchmarkRow,
  DatasetKey,
  ParetoRow,
  RobustnessRow,
  ShotCount,
} from '../../types/api';
import { AblationChart } from './AblationChart';
import { CategoryResultsTable } from './CategoryResultsTable';
import { ParetoChart } from './ParetoChart';
import type { ParetoDatasetKey } from './ParetoChart';
import { RobustnessChart } from './RobustnessChart';
import {
  CHART_HEIGHT_ABLATION,
  CHART_HEIGHT_SECONDARY,
  DATASET_LABELS,
  DATASET_OPTIONS,
  METRIC_LABELS,
  METRIC_OPTIONS,
  SHOT_OPTIONS,
  TABLE_SKELETON_HEIGHT,
  formatFps,
  formatMb,
  formatPct,
  formatPctPair,
  getSummaryMetricMean,
  getSummaryMetricStd,
} from './constants';
import type { BenchmarkMetricKey } from './constants';

export interface BenchmarkExplorerProps {
  onInspectCategory: (datasetKey: string, category: string) => void;
}

interface BenchmarkDataState {
  ablations: AblationRow[];
  robustness: RobustnessRow[];
  pareto: ParetoRow[];
  categories: CategoryBenchmarkRow[];
}

export function BenchmarkExplorer({ onInspectCategory }: BenchmarkExplorerProps) {
  const [dataset, setDataset] = useState<DatasetKey>('mvtec');
  const [kShots, setKShots] = useState<ShotCount>(5);
  const [metric, setMetric] = useState<BenchmarkMetricKey>('image_auroc');
  const [paretoDataset, setParetoDataset] = useState<ParetoDatasetKey>('mvtec');

  const [data, setData] = useState<BenchmarkDataState | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    Promise.all([
      getAblations(undefined, controller.signal),
      getRobustness(controller.signal),
      getPareto(undefined, controller.signal),
      getCategoryBenchmarks(undefined, controller.signal),
    ])
      .then(([ablations, robustness, pareto, categories]) => {
        if (!active) return;
        setData({ ablations, robustness, pareto, categories });
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        const message =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Unable to load benchmark evaluation data.';
        setError(message);
        setLoading(false);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [reloadTick]);

  const handleDatasetChange = useCallback((next: DatasetKey) => {
    setDataset(next);
    if (next === 'mvtec' || next === 'mvtec2') {
      setParetoDataset(next);
    }
  }, []);

  const handleRetry = useCallback(() => {
    setLoading(true);
    setError(null);
    setReloadTick((prev) => prev + 1);
  }, []);

  const summary = useMemo(() => {
    if (!data) {
      return {
        fullRow: undefined,
        patchcoreRow: undefined,
        mixedFull: null as number | null,
        mixedAnalytical: null as number | null,
      };
    }

    const fullRow = data.ablations.find(
      (r) =>
        r.dataset === dataset &&
        r.k_shots === kShots &&
        r.corruption === 'clean' &&
        r.preset === 'full_wavemem',
    );
    const patchcoreRow = data.ablations.find(
      (r) =>
        r.dataset === dataset &&
        r.k_shots === kShots &&
        r.corruption === 'clean' &&
        r.preset === 'patchcore_wrn50',
    );
    const mixedFull = getSummaryMetricMean(
      data.robustness.find(
        (r) => r.preset === 'full_wavemem' && r.corruption === 'mixed_lighting_noise',
      ),
      metric,
    );
    const mixedAnalytical = getSummaryMetricMean(
      data.robustness.find(
        (r) => r.preset === 'analytical_gate' && r.corruption === 'mixed_lighting_noise',
      ),
      metric,
    );

    return { fullRow, patchcoreRow, mixedFull, mixedAnalytical };
  }, [data, dataset, kShots, metric]);

  const datasetLabel = DATASET_LABELS[dataset] ?? dataset;
  const metricLabel = METRIC_LABELS[metric];
  const fullMean = getSummaryMetricMean(summary.fullRow, metric);
  const fullStd = getSummaryMetricStd(summary.fullRow, metric);
  const patchMean = getSummaryMetricMean(summary.patchcoreRow, metric);
  const memRatio =
    summary.fullRow?.memory_mb_mean && summary.patchcoreRow?.memory_mb_mean
      ? summary.patchcoreRow.memory_mb_mean / summary.fullRow.memory_mb_mean
      : null;
  const mixedDeltaPp =
    summary.mixedFull !== null && summary.mixedAnalytical !== null
      ? (summary.mixedFull - summary.mixedAnalytical) * 100
      : null;

  return (
    <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-4 px-4 py-4 md:px-6 md:py-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)]">
              Benchmark Explorer
            </h1>
            <StatusBadge tone="info" mono>
              {datasetLabel} · K={kShots}
            </StatusBadge>
            {data ? (
              <StatusBadge tone="neutral" mono>
                {data.categories.length} v3 categories
              </StatusBadge>
            ) : null}
          </div>
          <p className="text-[12.5px] text-[var(--ink-muted)]">
            Ablation, corruption robustness, memory Pareto, and per-category wavelet gate results
            across MVTec AD v1, MVTec AD 2, and VisA.
          </p>
        </div>

        <Button
          variant="secondary"
          size="sm"
          leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          onClick={handleRetry}
          loading={loading && Boolean(data)}
        >
          Refresh
        </Button>
      </div>

      <Card padding="sm" className="flex flex-wrap items-center gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold text-[var(--ink-muted)]">Dataset</span>
          <SegmentedControl
            ariaLabel="Benchmark dataset"
            options={DATASET_OPTIONS}
            value={dataset}
            onChange={handleDatasetChange}
            size="sm"
          />
        </div>

        <div className="hidden h-5 w-px bg-[var(--border-hairline)] sm:block" aria-hidden="true" />

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold text-[var(--ink-muted)]">Shots</span>
          <SegmentedControl
            ariaLabel="Few-shot count"
            options={SHOT_OPTIONS}
            value={kShots}
            onChange={setKShots}
            size="sm"
          />
        </div>

        <div className="hidden h-5 w-px bg-[var(--border-hairline)] xl:block" aria-hidden="true" />

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold text-[var(--ink-muted)]">Metric</span>
          <SegmentedControl
            ariaLabel="Benchmark metric"
            options={METRIC_OPTIONS}
            value={metric}
            onChange={setMetric}
            size="sm"
          />
        </div>
      </Card>

      {error ? (
        <Card
          padding="md"
          className="flex flex-wrap items-center justify-between gap-3 border-[var(--status-anomaly-border)] bg-[var(--status-anomaly-soft)]"
          role="alert"
        >
          <div className="flex items-start gap-2.5">
            <AlertCircle
              className="mt-0.5 h-4 w-4 shrink-0 text-[var(--status-anomaly)]"
              aria-hidden="true"
            />
            <div className="flex flex-col gap-0.5">
              <span className="text-[13px] font-semibold text-[var(--status-anomaly)]">
                Failed to load benchmark data
              </span>
              <span className="text-[12px] text-[var(--ink-secondary)]">{error}</span>
            </div>
          </div>
          <Button
            variant="danger"
            size="sm"
            leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={handleRetry}
          >
            Retry
          </Button>
        </Card>
      ) : null}

      <section
        aria-label="Selected benchmark summary"
        className="grid grid-cols-2 gap-3 xl:grid-cols-4"
      >
        <Card padding="sm" className="flex h-[84px] flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>WaveMem {metricLabel}</span>
            <Activity className="h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" aria-hidden="true" />
          </div>
          {loading && !data ? (
            <div className="flex flex-col gap-1.5">
              <Skeleton height={22} width="58%" />
              <Skeleton height={12} width="76%" />
            </div>
          ) : (
            <div className="flex flex-col gap-0.5">
              <span
                className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]"
                data-testid="summary-wavemem-score"
              >
                {formatPct(fullMean, 1)}
              </span>
              <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
                {formatPctPair(fullMean, fullStd, 1)} · n={summary.fullRow?.num_runs ?? 0}
              </span>
            </div>
          )}
        </Card>

        <Card padding="sm" className="flex h-[84px] flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>PatchCore WRN-50</span>
            <Cpu className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
          </div>
          {loading && !data ? (
            <div className="flex flex-col gap-1.5">
              <Skeleton height={22} width="54%" />
              <Skeleton height={12} width="72%" />
            </div>
          ) : (
            <div className="flex flex-col gap-0.5">
              <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]">
                {formatPct(patchMean, 1)}
              </span>
              <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
                {formatMb(summary.patchcoreRow?.memory_mb_mean, 2)}
                {memRatio !== null ? ` (${memRatio.toFixed(1)}× bank)` : ''}
              </span>
            </div>
          )}
        </Card>

        <Card padding="sm" className="flex h-[84px] flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>Memory Bank &amp; Speed</span>
            <Database className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
          </div>
          {loading && !data ? (
            <div className="flex flex-col gap-1.5">
              <Skeleton height={22} width="56%" />
              <Skeleton height={12} width="66%" />
            </div>
          ) : (
            <div className="flex flex-col gap-0.5">
              <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]">
                {formatMb(summary.fullRow?.memory_mb_mean, 2)}
              </span>
              <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
                {formatFps(summary.fullRow?.fps_mean, 1)} · 15% SE-Coreset
              </span>
            </div>
          )}
        </Card>

        <Card padding="sm" className="flex h-[84px] flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>Mixed L+N Gain (v1 K=5)</span>
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[var(--status-normal)]" aria-hidden="true" />
          </div>
          {loading && !data ? (
            <div className="flex flex-col gap-1.5">
              <Skeleton height={22} width="52%" />
              <Skeleton height={12} width="74%" />
            </div>
          ) : (
            <div className="flex flex-col gap-0.5">
              <span
                className="tabular-nums-mono text-[20px] font-semibold leading-none"
                style={{
                  color:
                    mixedDeltaPp !== null && mixedDeltaPp >= 0
                      ? 'var(--status-normal)'
                      : 'var(--ink-primary)',
                }}
              >
                {mixedDeltaPp !== null
                  ? `${mixedDeltaPp >= 0 ? '+' : ''}${mixedDeltaPp.toFixed(1)} pp`
                  : '--'}
              </span>
              <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
                {formatPct(summary.mixedFull, 1)} vs {formatPct(summary.mixedAnalytical, 1)} analytical
              </span>
            </div>
          )}
        </Card>
      </section>

      {loading && !data ? (
        <>
          <Card padding="md" className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-3">
              <Skeleton height={18} width={220} />
              <Skeleton height={22} width={160} />
            </div>
            <Skeleton height={CHART_HEIGHT_ABLATION} />
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {Array.from({ length: 6 }).map((_, idx) => (
                <Skeleton key={idx} height={58} />
              ))}
            </div>
          </Card>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card padding="md" className="flex flex-col gap-3">
              <Skeleton height={18} width={240} />
              <Skeleton height={CHART_HEIGHT_SECONDARY} />
              <Skeleton height={14} width="60%" />
            </Card>
            <Card padding="md" className="flex flex-col gap-3">
              <Skeleton height={18} width={240} />
              <Skeleton height={CHART_HEIGHT_SECONDARY} />
              <Skeleton height={14} width="60%" />
            </Card>
          </div>

          <Card padding="md" className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-3">
              <Skeleton height={18} width={220} />
              <Skeleton height={32} width={260} />
            </div>
            <Skeleton height={TABLE_SKELETON_HEIGHT} />
          </Card>
        </>
      ) : data ? (
        <>
          <AblationChart
            rows={data.ablations}
            dataset={dataset}
            kShots={kShots}
            metric={metric}
          />

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <RobustnessChart rows={data.robustness} metric={metric} />
            <ParetoChart
              rows={data.pareto}
              dataset={paretoDataset}
              onDatasetChange={setParetoDataset}
              metric={metric}
            />
          </div>

          <CategoryResultsTable
            rows={data.categories}
            activeDataset={dataset}
            activeMetric={metric}
            onInspectCategory={onInspectCategory}
          />
        </>
      ) : null}
    </div>
  );
}

export default BenchmarkExplorer;
