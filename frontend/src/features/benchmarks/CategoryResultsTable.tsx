import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, Search, Table2, X } from 'lucide-react';
import { Button, Card, SegmentedControl, StatusBadge } from '../../components';
import type { CategoryBenchmarkRow, DatasetKey } from '../../types/api';
import {
  DATASET_LABELS,
  SUBBAND_COLORS,
  extractCategoryGates,
  formatCategoryName,
  formatDatasetLabel,
  formatMb,
  formatPct,
  getDominantBand,
} from './constants';
import type { BenchmarkMetricKey } from './constants';

export interface CategoryResultsTableProps {
  rows: CategoryBenchmarkRow[];
  activeDataset: DatasetKey;
  activeMetric: BenchmarkMetricKey;
  onInspectCategory: (datasetKey: string, category: string) => void;
}

type ScopeMode = 'all' | 'current';
type SortColumn =
  | 'dataset'
  | 'category'
  | 'image_auroc'
  | 'pixel_auroc'
  | 'aupro_005'
  | 'memory_mb'
  | 'dominant_band';
type SortDirection = 'asc' | 'desc';

function SubbandSparkbar({ row }: { row: CategoryBenchmarkRow }) {
  const gates = extractCategoryGates(row);
  const maxVal = Math.max(0.01, ...gates.map((g) => g.value));
  const dominant = getDominantBand(row);
  const hasAny = gates.some((g) => g.value > 0);

  if (!hasAny || !dominant) {
    return <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">--</span>;
  }

  return (
    <div className="flex items-center justify-end gap-2.5">
      <div
        className="flex h-[18px] items-end gap-[2px]"
        role="img"
        aria-label={`7-band MR-FAG gate weights, dominant ${dominant.band} at ${dominant.value.toFixed(3)}`}
        title={gates.map((g) => `${g.band}: ${g.value.toFixed(3)}`).join(' · ')}
      >
        {gates.map((g) => {
          const pct = Math.max(12, Math.round((g.value / maxVal) * 100));
          const isPeak = g.band === dominant.band;
          return (
            <span
              key={g.band}
              className="w-[4px] rounded-t-[1px]"
              style={{
                height: `${pct}%`,
                backgroundColor: SUBBAND_COLORS[g.band],
                opacity: isPeak ? 1 : 0.45,
              }}
            />
          );
        })}
      </div>
      <span className="tabular-nums-mono inline-flex min-w-[68px] items-center justify-end gap-1 text-[11px] font-medium text-[var(--ink-secondary)]">
        <span className="font-semibold text-[var(--ink-primary)]">{dominant.band}</span>
        <span className="text-[var(--ink-muted)]">{dominant.value.toFixed(2)}</span>
      </span>
    </div>
  );
}

function getSortIcon(column: SortColumn, activeColumn: SortColumn, direction: SortDirection) {
  if (column !== activeColumn) {
    return <ArrowUpDown className="h-3 w-3 shrink-0 opacity-45" aria-hidden="true" />;
  }
  return direction === 'asc' ? (
    <ArrowUp className="h-3 w-3 shrink-0 text-[var(--accent-primary)]" aria-hidden="true" />
  ) : (
    <ArrowDown className="h-3 w-3 shrink-0 text-[var(--accent-primary)]" aria-hidden="true" />
  );
}

export function CategoryResultsTable({
  rows,
  activeDataset,
  activeMetric,
  onInspectCategory,
}: CategoryResultsTableProps) {
  const [scope, setScope] = useState<ScopeMode>('all');
  const [query, setQuery] = useState('');
  const [sortCol, setSortCol] = useState<SortColumn>('image_auroc');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');

  const activeDatasetCount = useMemo(
    () => rows.filter((r) => r.dataset === activeDataset).length,
    [rows, activeDataset],
  );

  const scopeOptions = useMemo(
    () => [
      { value: 'all' as const, label: `All datasets (${rows.length})` },
      {
        value: 'current' as const,
        label: `${DATASET_LABELS[activeDataset] ?? activeDataset} (${activeDatasetCount})`,
      },
    ],
    [rows.length, activeDataset, activeDatasetCount],
  );

  const filteredAndSorted = useMemo(() => {
    const trimmed = query.trim().toLowerCase();

    const filtered = rows.filter((row) => {
      if (scope === 'current' && row.dataset !== activeDataset) {
        return false;
      }
      if (!trimmed) return true;
      const dsLabel = formatDatasetLabel(row.dataset).toLowerCase();
      const cat = row.category.toLowerCase();
      const catSpaced = formatCategoryName(row.category).toLowerCase();
      const dom = getDominantBand(row)?.band.toLowerCase() ?? '';
      return (
        cat.includes(trimmed) ||
        catSpaced.includes(trimmed) ||
        row.dataset.toLowerCase().includes(trimmed) ||
        dsLabel.includes(trimmed) ||
        dom.includes(trimmed)
      );
    });

    const sorted = [...filtered].sort((a, b) => {
      const mul = sortDir === 'asc' ? 1 : -1;

      if (sortCol === 'dataset') {
        const cmp = a.dataset.localeCompare(b.dataset);
        return cmp !== 0 ? cmp * mul : a.category.localeCompare(b.category);
      }
      if (sortCol === 'category') {
        return a.category.localeCompare(b.category) * mul;
      }
      if (sortCol === 'dominant_band') {
        const va = getDominantBand(a)?.value ?? -1;
        const vb = getDominantBand(b)?.value ?? -1;
        return (va - vb) * mul;
      }

      const va = a[sortCol];
      const vb = b[sortCol];
      const na = typeof va === 'number' && Number.isFinite(va) ? va : null;
      const nb = typeof vb === 'number' && Number.isFinite(vb) ? vb : null;
      if (na === null && nb === null) return 0;
      if (na === null) return 1;
      if (nb === null) return -1;
      return (na - nb) * mul;
    });

    return sorted;
  }, [rows, scope, activeDataset, query, sortCol, sortDir]);

  const handleSort = (column: SortColumn) => {
    if (sortCol === column) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortCol(column);
      setSortDir(column === 'dataset' || column === 'category' ? 'asc' : 'desc');
    }
  };

  const getAriaSort = (column: SortColumn): 'ascending' | 'descending' | 'none' => {
    if (sortCol !== column) return 'none';
    return sortDir === 'asc' ? 'ascending' : 'descending';
  };

  const renderTh = (column: SortColumn, label: string, align: 'left' | 'right', highlight = false) => (
    <th
      scope="col"
      aria-sort={getAriaSort(column)}
      className={`border-b border-[var(--border-hairline)] px-3 py-2.5 text-[11px] font-semibold tracking-[0.01em] whitespace-nowrap ${
        align === 'right' ? 'text-right' : 'text-left'
      } ${highlight ? 'text-[var(--accent-primary)]' : 'text-[var(--ink-secondary)]'}`}
    >
      <button
        type="button"
        onClick={() => handleSort(column)}
        className={`inline-flex cursor-pointer items-center gap-1 rounded-[3px] transition-colors hover:text-[var(--ink-primary)] ${
          align === 'right' ? 'flex-row-reverse' : ''
        }`}
      >
        <span>{label}</span>
        {getSortIcon(column, sortCol, sortDir)}
      </button>
    </th>
  );

  return (
    <Card padding="none" className="flex flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--surface-plate)] px-4 py-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
            <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
              Per-Category Benchmark Matrix
            </h2>
            <StatusBadge tone="neutral" mono>
              {filteredAndSorted.length} / {rows.length}
            </StatusBadge>
          </div>
          <p className="text-[12px] text-[var(--ink-muted)]">
            WaveMem Full (K=5, 15% SE-Coreset) checkpoints with MR-FAG 7-band gate profiles
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl
            ariaLabel="Category table dataset scope"
            options={scopeOptions}
            value={scope}
            onChange={setScope}
            size="sm"
          />

          <div className="relative flex items-center">
            <Search
              className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[var(--ink-muted)]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search category or band..."
              aria-label="Search categories"
              className="h-8 w-[210px] rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] pr-7 pl-8 text-[12px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
            {query ? (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => setQuery('')}
                className="absolute right-2 cursor-pointer text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            ) : null}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] border-collapse text-left text-[12.5px]">
          <thead className="bg-[var(--surface-inset)]">
            <tr>
              {renderTh('dataset', 'Dataset', 'left')}
              {renderTh('category', 'Category', 'left')}
              {renderTh('image_auroc', 'Image AUROC', 'right', activeMetric === 'image_auroc')}
              {renderTh('pixel_auroc', 'Pixel AUROC', 'right', activeMetric === 'pixel_auroc')}
              {renderTh('aupro_005', 'AU-PRO@0.05', 'right', activeMetric === 'aupro_005')}
              {renderTh('memory_mb', 'Memory MB', 'right')}
              {renderTh('dominant_band', 'Dominant Wavelet Band', 'right')}
              <th
                scope="col"
                className="border-b border-[var(--border-hairline)] px-3 py-2.5 text-right text-[11px] font-semibold tracking-[0.01em] whitespace-nowrap text-[var(--ink-secondary)]"
              >
                Action
              </th>
            </tr>
          </thead>

          <tbody className="divide-y divide-[var(--border-hairline)] bg-[var(--surface-plate)]">
            {filteredAndSorted.length > 0 ? (
              filteredAndSorted.map((row) => {
                const isActiveDs = row.dataset === activeDataset;
                return (
                  <tr
                    key={`${row.dataset}::${row.category}::${row.k_shots}`}
                    className="transition-colors hover:bg-[var(--surface-inset)]"
                  >
                    <td className="px-3 py-2 whitespace-nowrap">
                      <StatusBadge tone={isActiveDs ? 'info' : 'neutral'}>
                        {formatDatasetLabel(row.dataset)}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-2 font-medium whitespace-nowrap text-[var(--ink-primary)] capitalize">
                      {formatCategoryName(row.category)}
                    </td>
                    <td className="tabular-nums-mono px-3 py-2 text-right whitespace-nowrap text-[var(--ink-primary)]">
                      {formatPct(row.image_auroc, 1)}
                    </td>
                    <td className="tabular-nums-mono px-3 py-2 text-right whitespace-nowrap text-[var(--ink-primary)]">
                      {formatPct(row.pixel_auroc, 1)}
                    </td>
                    <td className="tabular-nums-mono px-3 py-2 text-right whitespace-nowrap text-[var(--ink-primary)]">
                      {formatPct(row.aupro_005, 1)}
                    </td>
                    <td className="tabular-nums-mono px-3 py-2 text-right whitespace-nowrap text-[var(--ink-secondary)]">
                      {formatMb(row.memory_mb, 2)}
                    </td>
                    <td className="px-3 py-2 text-right whitespace-nowrap">
                      <SubbandSparkbar row={row} />
                    </td>
                    <td className="px-3 py-2 text-right whitespace-nowrap">
                      <Button
                        variant="secondary"
                        size="sm"
                        title={`Inspect ${row.category} on ${formatDatasetLabel(row.dataset)}`}
                        onClick={() => onInspectCategory(row.dataset, row.category)}
                      >
                        Inspect →
                      </Button>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td
                  colSpan={8}
                  className="px-4 py-10 text-center text-[12.5px] text-[var(--ink-muted)]"
                >
                  No categories match your filter{query ? ` “${query}”` : ''}.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
