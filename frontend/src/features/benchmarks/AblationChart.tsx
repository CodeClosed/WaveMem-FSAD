import { useMemo } from 'react';
import { BarChart3 } from 'lucide-react';
import { Card, StatusBadge } from '../../components';
import { EChartBox } from '../../lib/echarts';
import type { EChartOption } from '../../lib/echarts';
import type { AblationRow, DatasetKey, ShotCount } from '../../types/api';
import {
  CHART_HEIGHT_ABLATION,
  DATASET_LABELS,
  METRIC_LABELS,
  METRIC_OPTIONS,
  PRESET_META,
  PRESET_ORDER,
  escapeHtml,
  formatFps,
  formatMb,
  formatPct,
  formatPctPair,
  getSummaryMetricMean,
  getSummaryMetricStd,
} from './constants';
import type { BenchmarkMetricKey } from './constants';

export interface AblationChartProps {
  rows: AblationRow[];
  dataset: DatasetKey;
  kShots: ShotCount;
  metric: BenchmarkMetricKey;
}

export function AblationChart({ rows, dataset, kShots, metric }: AblationChartProps) {
  const { option, fullRow, deltaVsSpatial, hasData } = useMemo(() => {
    const byPreset = new Map<string, AblationRow>();
    for (const row of rows) {
      if (row.dataset === dataset && row.k_shots === kShots && row.corruption === 'clean') {
        byPreset.set(row.preset, row);
      }
    }

    const activeFull = byPreset.get('full_wavemem');
    const spatialRow = byPreset.get('spatial_only');
    const fullMean = getSummaryMetricMean(activeFull, metric);
    const spatialMean = getSummaryMetricMean(spatialRow, metric);
    const delta =
      fullMean !== null && spatialMean !== null ? (fullMean - spatialMean) * 100 : null;

    let minVal = 100;
    for (const preset of PRESET_ORDER) {
      const r = byPreset.get(preset);
      for (const m of METRIC_OPTIONS) {
        const v = getSummaryMetricMean(r, m.value);
        if (v !== null && Number.isFinite(v)) {
          minVal = Math.min(minVal, v * 100);
        }
      }
    }
    const yMin = Number.isFinite(minVal) && minVal < 100 ? Math.max(0, Math.floor((minVal - 8) / 10) * 10) : 0;

    const series = PRESET_ORDER.map((preset) => {
      const meta = PRESET_META[preset];
      const row = byPreset.get(preset);
      const isHero = preset === 'full_wavemem';

      return {
        name: meta.label,
        type: 'bar' as const,
        barMaxWidth: 20,
        barGap: '16%',
        data: METRIC_OPTIONS.map((m) => {
          const val = getSummaryMetricMean(row, m.value);
          const isActiveMetric = m.value === metric;
          return {
            value: val !== null && Number.isFinite(val) ? Number((val * 100).toFixed(2)) : null,
            itemStyle: {
              color: meta.color,
              opacity: isActiveMetric ? (isHero ? 1 : 0.92) : isHero ? 0.5 : 0.36,
              borderColor: isHero && isActiveMetric ? '#162235' : 'transparent',
              borderWidth: isHero && isActiveMetric ? 1 : 0,
              borderRadius: [3, 3, 0, 0],
            },
          };
        }),
      };
    });

    const chartOption: EChartOption = {
      animation: true,
      animationDuration: 240,
      grid: {
        left: 44,
        right: 16,
        top: 22,
        bottom: 58,
      },
      legend: {
        bottom: 0,
        itemWidth: 10,
        itemHeight: 10,
        itemGap: 14,
        textStyle: {
          color: '#334155',
          fontSize: 11,
          fontFamily: '"Inter", "Segoe UI", sans-serif',
        },
        data: PRESET_ORDER.map((p) => PRESET_META[p].label),
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(34, 81, 168, 0.05)' } },
        backgroundColor: '#162235',
        borderColor: '#2a3b56',
        borderWidth: 1,
        padding: [10, 12],
        textStyle: {
          color: '#f8fafc',
          fontSize: 11,
          fontFamily: '"JetBrains Mono", ui-monospace, monospace',
        },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [params];
          if (items.length === 0) return '';
          const first = items[0] as { dataIndex?: number };
          const metricIdx = typeof first?.dataIndex === 'number' ? first.dataIndex : 0;
          const m = METRIC_OPTIONS[metricIdx] ?? METRIC_OPTIONS[0];
          const lines = [
            `<div style="font-weight:600;margin-bottom:6px;color:#f8fafc">${escapeHtml(m.label)} · ${escapeHtml(DATASET_LABELS[dataset] ?? dataset)} (K=${kShots})</div>`,
          ];
          for (const preset of PRESET_ORDER) {
            const meta = PRESET_META[preset];
            const row = byPreset.get(preset);
            const mean = getSummaryMetricMean(row, m.value);
            const std = getSummaryMetricStd(row, m.value);
            const weight = preset === 'full_wavemem' ? '700' : '400';
            const runs = row?.num_runs ?? 0;
            lines.push(
              `<div style="display:flex;align-items:center;justify-content:space-between;gap:14px;line-height:1.55;font-weight:${weight}">` +
                `<span style="display:inline-flex;align-items:center;gap:6px">` +
                `<span style="width:8px;height:8px;border-radius:2px;background:${meta.color};display:inline-block"></span>` +
                `${escapeHtml(meta.shortLabel)}</span>` +
                `<span>${formatPctPair(mean, std, 1)} · ${formatFps(row?.fps_mean)} · ${formatMb(row?.memory_mb_mean)} · n=${runs}</span>` +
                `</div>`,
            );
          }
          return lines.join('');
        },
      },
      xAxis: {
        type: 'category',
        data: METRIC_OPTIONS.map((m) => m.label),
        axisLine: { lineStyle: { color: '#d5dce6' } },
        axisTick: { show: false },
        axisLabel: {
          interval: 0,
          margin: 10,
          formatter: (val: string) =>
            val === METRIC_LABELS[metric] ? `{active|${val}}` : `{idle|${val}}`,
          rich: {
            active: {
              color: '#111827',
              fontWeight: 700,
              fontSize: 11.5,
              fontFamily: '"Inter", "Segoe UI", sans-serif',
            },
            idle: {
              color: '#526074',
              fontWeight: 500,
              fontSize: 11.5,
              fontFamily: '"Inter", "Segoe UI", sans-serif',
            },
          },
        },
      },
      yAxis: {
        type: 'value',
        min: yMin,
        max: 100,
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
      fullRow: activeFull,
      deltaVsSpatial: delta,
      hasData: byPreset.size > 0,
    };
  }, [rows, dataset, kShots, metric]);

  const datasetLabel = DATASET_LABELS[dataset] ?? dataset;
  const metricLabel = METRIC_LABELS[metric];
  const fullMean = getSummaryMetricMean(fullRow, metric);
  const fullStd = getSummaryMetricStd(fullRow, metric);

  return (
    <Card padding="md" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
            <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
              Preset Ablation Comparison
            </h2>
          </div>
          <p className="text-[12px] text-[var(--ink-muted)]">
            {datasetLabel} · K={kShots} clean evaluation · Focused metric:{' '}
            <span className="font-medium text-[var(--ink-secondary)]">{metricLabel}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {fullRow ? (
            <span data-testid="ablation-hero-badge">
              <StatusBadge tone="info" mono>
                full_wavemem {formatPct(fullMean, 1)}
                {fullStd !== null ? ` ± ${(fullStd * 100).toFixed(1)}%` : ''}
              </StatusBadge>
            </span>
          ) : null}
          {deltaVsSpatial !== null ? (
            <StatusBadge tone={deltaVsSpatial >= 0 ? 'normal' : 'warning'} mono>
              {deltaVsSpatial >= 0 ? '+' : ''}
              {deltaVsSpatial.toFixed(1)} pp vs spatial_only
            </StatusBadge>
          ) : null}
        </div>
      </div>

      {hasData ? (
        <EChartBox
          option={option}
          height={CHART_HEIGHT_ABLATION}
          ariaLabel={`Preset ablation grouped bar chart for ${datasetLabel} K=${kShots} focusing on ${metricLabel}`}
        />
      ) : (
        <div
          className="plate-grid-bg flex items-center justify-center rounded-[var(--radius-sm)] border border-[var(--border-hairline)] text-[12px] text-[var(--ink-muted)]"
          style={{ height: `${CHART_HEIGHT_ABLATION}px` }}
        >
          No ablation rows available for {datasetLabel} at K={kShots}.
        </div>
      )}

      <div className="grid grid-cols-2 gap-2 border-t border-[var(--border-hairline)] pt-2.5 sm:grid-cols-3 lg:grid-cols-6">
        {PRESET_ORDER.map((preset) => {
          const row = rows.find(
            (r) =>
              r.dataset === dataset &&
              r.k_shots === kShots &&
              r.corruption === 'clean' &&
              r.preset === preset,
          );
          const meta = PRESET_META[preset];
          const isHero = preset === 'full_wavemem';
          return (
            <div
              key={preset}
              className="flex flex-col gap-0.5 rounded-[var(--radius-sm)] border px-2 py-1.5"
              style={{
                borderColor: isHero ? 'var(--status-info-border)' : 'var(--border-hairline)',
                backgroundColor: isHero ? 'var(--accent-primary-soft)' : 'var(--surface-inset)',
              }}
            >
              <div className="flex items-center gap-1.5">
                <span
                  className="h-2 w-2 shrink-0 rounded-[2px]"
                  style={{ backgroundColor: meta.color }}
                  aria-hidden="true"
                />
                <span className="truncate text-[11px] font-medium text-[var(--ink-secondary)]">
                  {meta.shortLabel}
                </span>
              </div>
              <div className="tabular-nums-mono text-[13px] font-semibold text-[var(--ink-primary)]">
                {formatPct(getSummaryMetricMean(row, metric), 1)}
              </div>
              <div className="tabular-nums-mono text-[10px] text-[var(--ink-muted)]">
                {row ? `${formatMb(row.memory_mb_mean, 2)} · ${row.num_runs}r` : 'No data'}
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}
