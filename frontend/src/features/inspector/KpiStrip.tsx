import { Activity, AlertTriangle, CheckCircle2, Clock, Database } from 'lucide-react';
import { Card, Skeleton } from '../../components';
import type { InspectResponse } from '../../types/api';

export interface KpiStripProps {
  result: InspectResponse | null;
  threshold: number;
  loading: boolean;
}

export function KpiStrip({ result, threshold, loading }: KpiStripProps) {
  const showSkeleton = loading && !result;

  const score = result?.image_score ?? 0;
  const isAnomaly = result !== null && score >= threshold;
  const delta = score - threshold;
  const deltaFormatted = `${delta >= 0 ? '+' : ''}${delta.toFixed(2)} vs threshold`;

  const verdictColor = isAnomaly ? 'var(--status-anomaly)' : 'var(--status-normal)';
  const verdictBg = isAnomaly ? 'var(--status-anomaly-soft)' : 'var(--status-normal-soft)';
  const verdictBorder = isAnomaly ? 'var(--status-anomaly-border)' : 'var(--status-normal-border)';

  return (
    <section
      aria-label="Inspection KPI summary"
      className="grid grid-cols-2 gap-3 xl:grid-cols-4"
    >
      <Card
        padding="sm"
        className="flex h-[84px] flex-col justify-between"
      >
        <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
          <span>Anomaly Score (z)</span>
          <Activity className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
        </div>
        {showSkeleton ? (
          <div className="flex flex-col gap-1.5">
            <Skeleton height={24} width="60%" />
            <Skeleton height={12} width="78%" />
          </div>
        ) : result ? (
          <div className="flex flex-col gap-0.5">
            <div className="flex items-baseline gap-2">
              <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]">
                {score.toFixed(2)}
              </span>
              {loading ? (
                <span className="text-[11px] text-[var(--ink-muted)]">updating</span>
              ) : null}
            </div>
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
              alpha {result.effective_alpha.toFixed(3)} · {result.retained_patches.toLocaleString()} patches
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-0.5">
            <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-muted)]">
              --
            </span>
            <span className="text-[11px] text-[var(--ink-muted)]">Awaiting inspection</span>
          </div>
        )}
      </Card>

      <div
        className="flex h-[84px] flex-col justify-between rounded-[var(--radius-md)] border p-3 transition-[background-color,border-color] duration-[150ms]"
        style={
          result && !showSkeleton
            ? {
                backgroundColor: verdictBg,
                borderColor: verdictBorder,
              }
            : {
                backgroundColor: 'var(--surface-plate)',
                borderColor: 'var(--border-hairline)',
              }
        }
      >
        <div
          className="flex items-center justify-between gap-2 text-[11px] font-medium"
          style={{ color: result && !showSkeleton ? verdictColor : 'var(--ink-muted)' }}
        >
          <span>Inspection Verdict</span>
          {result && !showSkeleton ? (
            isAnomaly ? (
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            )
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
          )}
        </div>
        {showSkeleton ? (
          <div className="flex flex-col gap-1.5">
            <Skeleton height={22} width="72%" />
            <Skeleton height={12} width="64%" />
          </div>
        ) : result ? (
          <div className="flex flex-col gap-0.5">
            <span
              className="text-[17px] font-semibold leading-none tracking-[-0.01em]"
              style={{ color: verdictColor }}
              data-testid="inspection-verdict"
            >
              {isAnomaly ? 'Anomaly Detected' : 'Normal'}
            </span>
            <span
              className="tabular-nums-mono text-[11px] font-medium"
              style={{ color: verdictColor }}
              data-testid="verdict-delta"
            >
              {deltaFormatted}
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-0.5">
            <span className="text-[17px] font-semibold leading-none text-[var(--ink-muted)]">
              Standby
            </span>
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
              tau {threshold.toFixed(1)}
            </span>
          </div>
        )}
      </div>

      <Card padding="sm" className="flex h-[84px] flex-col justify-between">
        <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
          <span>Memory Footprint</span>
          <Database className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
        </div>
        {showSkeleton ? (
          <div className="flex flex-col gap-1.5">
            <Skeleton height={24} width="54%" />
            <Skeleton height={12} width="68%" />
          </div>
        ) : result ? (
          <div className="flex flex-col gap-0.5">
            <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]">
              {result.memory_mb.toFixed(2)} MB
            </span>
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
              {result.image_size}x{result.image_size} input grid
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-0.5">
            <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-muted)]">
              --
            </span>
            <span className="text-[11px] text-[var(--ink-muted)]">Coreset bank size</span>
          </div>
        )}
      </Card>

      <Card padding="sm" className="flex h-[84px] flex-col justify-between">
        <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--ink-muted)]">
          <span>Inference Latency</span>
          <Clock className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
        </div>
        {showSkeleton ? (
          <div className="flex flex-col gap-1.5">
            <Skeleton height={24} width="58%" />
            <Skeleton height={12} width="62%" />
          </div>
        ) : result ? (
          <div className="flex flex-col gap-0.5">
            <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-primary)]">
              {result.inference_ms.toFixed(1)} ms
            </span>
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
              {result.inference_ms > 0
                ? `${(1000 / result.inference_ms).toFixed(1)} FPS equiv.`
                : 'single frame'}
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-0.5">
            <span className="tabular-nums-mono text-[20px] font-semibold leading-none text-[var(--ink-muted)]">
              --
            </span>
            <span className="text-[11px] text-[var(--ink-muted)]">Forward pass time</span>
          </div>
        )}
      </Card>
    </section>
  );
}
