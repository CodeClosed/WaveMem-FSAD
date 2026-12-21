import { useMemo } from 'react';
import { ShieldAlert } from 'lucide-react';
import { Card, StatusBadge } from '../../components';
import { EChartBox } from '../../lib/echarts';
import type { EChartOption } from '../../lib/echarts';
import type { RobustnessRow } from '../../types/api';
import {
  CHART_HEIGHT_SECONDARY,
  CORRUPTION_LABELS,
  CORRUPTION_ORDER,
  METRIC_LABELS,
  PRESET_META,
  ROBUSTNESS_PRESETS,
  escapeHtml,
  formatPct,
  formatPctPair,
  getSummaryMetricMean,
  getSummaryMetricStd,
} from './constants';
import type { BenchmarkMetricKey } from './constants';

export interface RobustnessChartProps {
  rows: RobustnessRow[];
  metric: BenchmarkMetricKey;
}

export function RobustnessChart({ rows, metric }: RobustnessChartProps) {
  const { option, mixedGainVsAnalytical, hasData } = useMemo(() => {
    const lookup = new Map<string, RobustnessRow>();
    for (const row of rows) {
      lookup.set(`${row.preset}::${row.corruption}`, row);
    }

    const fullMixed = getSummaryMetricMean(lookup.get('full_wavemem::mixed_lighting_noise'), metric);
    const analyticalMixed = getSummaryMetricMean(
      lookup.get('analytical_gate::mixed_lighting_noise'),
      metric,
    );
    const gain =
      fullMixed !== null && analyticalMixed !== null ? (fullMixed - analyticalMixed) * 100 : null;

    let minVal = 100;
    for (const preset of ROBUSTNESS_PRESETS) {
      for (const corruption of CORRUPTION_ORDER) {
        const v = getSummaryMetricMean(lookup.get(`${preset}::${corruption}`), metric);
        if (v !== null && Number.isFinite(v)) {
          minVal = Math.min(minVal, v * 100);
        }
      }
    }
    const yMin = Number.isFinite(minVal) && minVal < 100 ? Math.max(0, Math.floor((minVal - 8) / 10) * 10) : 0;

    const series = ROBUSTNESS_PRESETS.map((preset) => {
      const meta = PRESET_META[preset];
      const isHero = preset === 'full_wavemem';
      return {
        name: meta.shortLabel,
        type: 'line' as const,
        smooth: false,
        symbol: isHero ? 'circle' : 'emptyCircle',
        symbolSize: isHero ? 7 : 5,
        lineStyle: {
          color: meta.color,
          width: isHero ? 2.6 : 1.75,
          type: preset === 'analytical_gate' ? ('dashed' as const) : ('solid' as const),
        },
        itemStyle: {
          color: meta.color,
        },
        data: CORRUPTION_ORDER.map((corruption) => {
          const val = getSummaryMetricMean(lookup.get(`${preset}::${corruption}`), metric);
          return val !== null && Number.isFinite(val) ? Number((val * 100).toFixed(2)) : null;
        }),
      };
    });

    const chartOption: EChartOption = {
      animation: true,
      animationDuration: 240,
      grid: {
        left: 44,
        right: 16,
        top: 18,
        bottom: 62,
      },
      legend: {
        bottom: 0,
        itemWidth: 14,
        itemHeight: 8,
        itemGap: 14,
        textStyle: {
          color: '#334155',
          fontSize: 11,
          fontFamily: '"JetBrains Mono", ui-monospace, monospace',
        },
        data: ROBUSTNESS_PRESETS.map((p) => PRESET_META[p].shortLabel),
      },
      tooltip: {
        trigger: 'axis',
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
          const idx = typeof first?.dataIndex === 'number' ? first.dataIndex : 0;
          const corruption = CORRUPTION_ORDER[idx] ?? CORRUPTION_ORDER[0];
          const corrLabel = CORRUPTION_LABELS[corruption].label;
          const lines = [
            `<div style="font-weight:600;margin-bottom:6px;color:#f8fafc">${escapeHtml(corrLabel)} · ${escapeHtml(METRIC_LABELS[metric])}</div>`,
          ];
          for (const preset of ROBUSTNESS_PRESETS) {
            const meta = PRESET_META[preset];
            const row = lookup.get(`${preset}::${corruption}`);
            const mean = getSummaryMetricMean(row, metric);
            const std = getSummaryMetricStd(row, metric);
            const weight = preset === 'full_wavemem' ? '700' : '400';
            lines.push(
              `<div style="display:flex;align-items:center;justify-content:space-between;gap:14px;line-height:1.55;font-weight:${weight}">` +
                `<span style="display:inline-flex;align-items:center;gap:6px">` +
                `<span style="width:8px;height:8px;border-radius:999px;background:${meta.color};display:inline-block"></span>` +
                `${escapeHtml(meta.shortLabel)}</span>` +
                `<span>${formatPctPair(mean, std, 1)}</span>` +
                `</div>`,
            );
          }
          return lines.join('');
        },
      },
      xAxis: {
        type: 'category',
        boundaryGap: false,
        data: CORRUPTION_ORDER.map((c) => CORRUPTION_LABELS[c].axisLabel),
        axisLine: { lineStyle: { color: '#d5dce6' } },
        axisTick: { show: false },
        axisLabel: {
          interval: 0,
          color: '#334155',
          fontSize: 10.5,
          lineHeight: 13,
          fontFamily: '"Inter", "Segoe UI", sans-serif',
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
      mixedGainVsAnalytical: gain,
      hasData: lookup.size > 0,
    };
  }, [rows, metric]);

  return (
    <Card padding="md" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
            <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
              Corruption Robustness Stress Test
            </h2>
          </div>
          <p className="text-[12px] text-[var(--ink-muted)]">
            MVTec AD v1 · K=5 · {METRIC_LABELS[metric]} across 6 optical &amp; sensor corruptions
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          {mixedGainVsAnalytical !== null ? (
            <StatusBadge tone={mixedGainVsAnalytical >= 0 ? 'normal' : 'warning'} mono>
              Mixed L+N: {mixedGainVsAnalytical >= 0 ? '+' : ''}
              {mixedGainVsAnalytical.toFixed(1)} pp vs analytical
            </StatusBadge>
          ) : (
            <StatusBadge tone="neutral">MVTec v1 · K=5</StatusBadge>
          )}
        </div>
      </div>

      {hasData ? (
        <EChartBox
          option={option}
          height={CHART_HEIGHT_SECONDARY}
          ariaLabel={`Robustness stress test line chart for ${METRIC_LABELS[metric]} on MVTec AD v1 K=5`}
        />
      ) : (
        <div
          className="plate-grid-bg flex items-center justify-center rounded-[var(--radius-sm)] border border-[var(--border-hairline)] text-[12px] text-[var(--ink-muted)]"
          style={{ height: `${CHART_HEIGHT_SECONDARY}px` }}
        >
          No robustness stress-test rows available.
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2 text-[11px] text-[var(--ink-muted)]">
        <span>
          Clean → Mixed L+N retention (full_wavemem):{' '}
          <span className="tabular-nums-mono font-semibold text-[var(--ink-primary)]">
            {formatPct(
              getSummaryMetricMean(
                rows.find((r) => r.preset === 'full_wavemem' && r.corruption === 'clean'),
                metric,
              ),
              1,
            )}{' '}
            →{' '}
            {formatPct(
              getSummaryMetricMean(
                rows.find(
                  (r) => r.preset === 'full_wavemem' && r.corruption === 'mixed_lighting_noise',
                ),
                metric,
              ),
              1,
            )}
          </span>
        </span>
        <span>Dashed line: analytical_gate</span>
      </div>
    </Card>
  );
}
