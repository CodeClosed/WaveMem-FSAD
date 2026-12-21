import { useMemo } from 'react';
import { GitCommitHorizontal } from 'lucide-react';
import { Card, SegmentedControl } from '../../components';
import { EChartBox } from '../../lib/echarts';
import type { EChartOption } from '../../lib/echarts';
import type { ParetoRow } from '../../types/api';
import {
  CHART_HEIGHT_SECONDARY,
  DATASET_LABELS,
  METRIC_LABELS,
  PRESET_META,
  escapeHtml,
  formatFps,
  formatMb,
  formatPct,
  formatPctPair,
  getSummaryMetricMean,
  getSummaryMetricStd,
} from './constants';
import type { BenchmarkMetricKey } from './constants';

export type ParetoDatasetKey = 'mvtec' | 'mvtec2';

export interface ParetoChartProps {
  rows: ParetoRow[];
  dataset: ParetoDatasetKey;
  onDatasetChange: (next: ParetoDatasetKey) => void;
  metric: BenchmarkMetricKey;
}

const PARETO_DATASET_OPTIONS = [
  { value: 'mvtec' as const, label: 'MVTec AD v1' },
  { value: 'mvtec2' as const, label: 'MVTec AD 2' },
];

const PARETO_PRESETS = [
  { key: 'full_wavemem', label: 'WaveMem SE-Coreset (full_wavemem)', color: PRESET_META.full_wavemem.color },
  { key: 'mrfag_kcenter', label: 'Standard k-Center (mrfag_kcenter)', color: PRESET_META.mrfag_kcenter.color },
] as const;

interface ParetoPoint {
  value: [number, number];
  ratio: number;
  mean: number;
  std: number | null;
  fps: number | null;
  memoryMb: number;
  numRuns: number;
  presetLabel: string;
}

export function ParetoChart({ rows, dataset, onDatasetChange, metric }: ParetoChartProps) {
  const { option, bestRatioText, hasData } = useMemo(() => {
    let minY = 100;
    let maxY = 0;
    let maxX = 1;
    let anyRows = false;

    const series = PARETO_PRESETS.map(({ key, label, color }) => {
      const subset = rows
        .filter((r) => r.dataset === dataset && r.preset === key)
        .sort((a, b) => a.coreset_ratio - b.coreset_ratio);

      const points: ParetoPoint[] = [];
      for (const row of subset) {
        const mem = row.memory_mb_mean;
        const mean = getSummaryMetricMean(row, metric);
        if (mem === null || mean === null || !Number.isFinite(mem) || !Number.isFinite(mean)) {
          continue;
        }
        anyRows = true;
        const yPct = Number((mean * 100).toFixed(2));
        minY = Math.min(minY, yPct);
        maxY = Math.max(maxY, yPct);
        maxX = Math.max(maxX, mem);
        points.push({
          value: [Number(mem.toFixed(3)), yPct],
          ratio: row.coreset_ratio,
          mean,
          std: getSummaryMetricStd(row, metric),
          fps: row.fps_mean,
          memoryMb: mem,
          numRuns: row.num_runs,
          presetLabel: label,
        });
      }

      const isHero = key === 'full_wavemem';
      return {
        name: label,
        type: 'line' as const,
        smooth: false,
        symbol: isHero ? 'circle' : 'diamond',
        symbolSize: isHero ? 8 : 7,
        lineStyle: {
          color,
          width: isHero ? 2.5 : 1.85,
          type: isHero ? ('solid' as const) : ('dashed' as const),
        },
        itemStyle: {
          color,
          borderColor: '#ffffff',
          borderWidth: 1,
        },
        data: points,
      };
    });

    const yMin = anyRows ? Math.max(0, Math.floor((minY - 6) / 5) * 5) : 0;
    const yMax = anyRows ? Math.min(100, Math.ceil((maxY + 4) / 5) * 5) : 100;
    const xMax = anyRows ? Math.ceil(maxX + 0.8) : 12;

    const se15 = rows.find(
      (r) => r.dataset === dataset && r.preset === 'full_wavemem' && Math.abs(r.coreset_ratio - 0.15) < 0.001,
    );
    const se15Text = se15
      ? `15% default: ${formatPct(getSummaryMetricMean(se15, metric), 1)} @ ${formatMb(se15.memory_mb_mean, 2)} (${formatFps(se15.fps_mean)})`
      : 'Ratio sweep: 5% → 100%';

    const chartOption: EChartOption = {
      animation: true,
      animationDuration: 240,
      grid: {
        left: 44,
        right: 18,
        top: 18,
        bottom: 66,
      },
      legend: {
        bottom: 0,
        itemWidth: 14,
        itemHeight: 8,
        itemGap: 14,
        textStyle: {
          color: '#334155',
          fontSize: 11,
          fontFamily: '"Inter", "Segoe UI", sans-serif',
        },
        data: PARETO_PRESETS.map((p) => p.label),
      },
      tooltip: {
        trigger: 'item',
        backgroundColor: '#162235',
        borderColor: '#2a3b56',
        borderWidth: 1,
        padding: [10, 12],
        textStyle: {
          color: '#f8fafc',
          fontSize: 11,
          fontFamily: '"JetBrains Mono", ui-monospace, monospace',
        },
        formatter: (param: unknown) => {
          const item = param as { data?: ParetoPoint };
          const d = item?.data;
          if (!d) return '';
          const ratioPct = `${Math.round(d.ratio * 100)}%`;
          return (
            `<div style="line-height:1.55">` +
            `<div style="font-weight:700;margin-bottom:4px">${escapeHtml(d.presetLabel)}</div>` +
            `<div>Coreset ratio: <strong>${ratioPct}</strong></div>` +
            `<div>${escapeHtml(METRIC_LABELS[metric])}: <strong>${formatPctPair(d.mean, d.std, 1)}</strong></div>` +
            `<div>Memory bank: <strong>${formatMb(d.memoryMb, 2)}</strong></div>` +
            `<div>Throughput: <strong>${formatFps(d.fps, 1)}</strong> · n=${d.numRuns}</div>` +
            `</div>`
          );
        },
      },
      xAxis: {
        type: 'value',
        name: 'Memory Bank (MB)',
        nameLocation: 'middle',
        nameGap: 24,
        nameTextStyle: {
          color: '#526074',
          fontSize: 11,
          fontFamily: '"Inter", "Segoe UI", sans-serif',
        },
        min: 0,
        max: xMax,
        axisLine: { lineStyle: { color: '#d5dce6' } },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: '#edf1f6' } },
        axisLabel: {
          color: '#526074',
          fontSize: 10.5,
          fontFamily: '"JetBrains Mono", ui-monospace, monospace',
          formatter: '{value} MB',
        },
      },
      yAxis: {
        type: 'value',
        min: yMin,
        max: yMax,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: '#edf1f6' } },
        axisLabel: {
          color: '#526074',
          fontSize: 10.5,
          fontFamily: '"JetBrains Mono", ui-monospace, monospace',
          formatter: '{value}%',
        },
      },
      series,
    };

    return {
      option: chartOption,
      bestRatioText: se15Text,
      hasData: anyRows,
    };
  }, [rows, dataset, metric]);

  const datasetLabel = DATASET_LABELS[dataset] ?? dataset;

  return (
    <Card padding="md" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <GitCommitHorizontal className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
            <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
              Memory vs. Accuracy Pareto Frontier
            </h2>
          </div>
          <p className="text-[12px] text-[var(--ink-muted)]">
            {datasetLabel} · {METRIC_LABELS[metric]} across coreset ratios 5%–100%
          </p>
        </div>

        <SegmentedControl
          ariaLabel="Pareto chart dataset"
          options={PARETO_DATASET_OPTIONS}
          value={dataset}
          onChange={onDatasetChange}
          size="sm"
        />
      </div>

      {hasData ? (
        <EChartBox
          option={option}
          height={CHART_HEIGHT_SECONDARY}
          ariaLabel={`Memory Pareto frontier chart for ${datasetLabel} comparing WaveMem SE-Coreset and Standard k-Center on ${METRIC_LABELS[metric]}`}
        />
      ) : (
        <div
          className="plate-grid-bg flex items-center justify-center rounded-[var(--radius-sm)] border border-[var(--border-hairline)] text-[12px] text-[var(--ink-muted)]"
          style={{ height: `${CHART_HEIGHT_SECONDARY}px` }}
        >
          No Pareto sweep rows available for {datasetLabel}.
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2 text-[11px] text-[var(--ink-muted)]">
        <span className="tabular-nums-mono font-medium text-[var(--ink-secondary)]">
          {bestRatioText}
        </span>
        <span>Hover points for ratio, memory &amp; FPS</span>
      </div>
    </Card>
  );
}
