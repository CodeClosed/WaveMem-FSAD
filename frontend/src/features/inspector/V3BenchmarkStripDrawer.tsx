import { useState } from 'react';
import { ChevronDown, ChevronUp, Image as ImageIcon } from 'lucide-react';
import { Card, StatusBadge } from '../../components';
import type { CategoryEntry } from '../../types/api';

export interface V3BenchmarkStripDrawerProps {
  datasetLabel: string;
  entry: CategoryEntry | null;
}

export function V3BenchmarkStripDrawer({
  datasetLabel,
  entry,
}: V3BenchmarkStripDrawerProps) {
  const [expanded, setExpanded] = useState(false);

  if (!entry) return null;

  const metrics = entry.metrics;
  const hasArtifacts = Boolean(entry.strip_url || entry.gates_url);

  const fmtPct = (v: number | undefined | null) =>
    typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '--';

  return (
    <Card padding="sm" className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <h3 className="truncate text-[13px] font-semibold text-[var(--ink-primary)]">
            v3 Benchmark Reference — {entry.category}
          </h3>
          <StatusBadge tone="neutral">{datasetLabel}</StatusBadge>
        </div>

        {hasArtifacts ? (
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] px-2.5 py-1 text-[12px] font-medium text-[var(--ink-secondary)] transition-colors duration-[150ms] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ImageIcon className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{expanded ? 'Hide artifacts' : 'View strip & gates'}</span>
            {expanded ? (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        ) : null}
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <MetricCell label="Image AUROC" value={fmtPct(metrics?.image_auroc)} />
        <MetricCell label="Pixel AUROC" value={fmtPct(metrics?.pixel_auroc)} />
        <MetricCell label="AU-PRO@0.05" value={fmtPct(metrics?.aupro_005)} />
        <MetricCell
          label="Memory"
          value={
            typeof metrics?.memory_mb === 'number'
              ? `${metrics.memory_mb.toFixed(2)} MB`
              : '--'
          }
        />
      </div>

      {expanded && hasArtifacts ? (
        <div className="grid grid-cols-1 gap-3 border-t border-[var(--border-hairline)] pt-3 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          {entry.strip_url ? (
            <figure className="flex flex-col gap-1.5">
              <figcaption className="text-[11px] font-medium text-[var(--ink-muted)]">
                Pre-rendered localization strip
              </figcaption>
              <div className="plate-grid-bg overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-hairline)] p-1.5">
                <img
                  src={entry.strip_url}
                  alt={`${entry.category} localization strip`}
                  className="h-auto w-full rounded-[2px] object-contain"
                />
              </div>
            </figure>
          ) : null}
          {entry.gates_url ? (
            <figure className="flex flex-col gap-1.5">
              <figcaption className="text-[11px] font-medium text-[var(--ink-muted)]">
                Pre-rendered MR-FAG gate distribution
              </figcaption>
              <div className="plate-grid-bg overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-hairline)] p-1.5">
                <img
                  src={entry.gates_url}
                  alt={`${entry.category} MR-FAG gates`}
                  className="h-auto w-full rounded-[2px] object-contain"
                />
              </div>
            </figure>
          ) : null}
        </div>
      ) : null}
    </Card>
  );
}

function MetricCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col gap-0.5 rounded-[var(--radius-sm)] bg-[var(--surface-inset)] px-2.5 py-2">
      <span className="text-[11px] text-[var(--ink-muted)]">{label}</span>
      <span className="tabular-nums-mono text-[14px] font-semibold text-[var(--ink-primary)]">
        {value}
      </span>
    </div>
  );
}
