import { useMemo } from 'react';
import { Card, StatusBadge } from '../../components';
import { EChartBox } from '../../lib/echarts';
import type { EChartOption } from '../../lib/echarts';
import { SUBBAND_ORDER } from '../../types/api';

export interface MrfagGateChartProps {
  gates: Record<string, number> | null | undefined;
  title?: string;
}

const BAND_META: Record<string, { role: string; color: string }> = {
  LL2: { role: 'Approx (L2)', color: '#64748b' },
  LH2: { role: 'Coarse (L2)', color: '#334155' },
  HL2: { role: 'Coarse (L2)', color: '#334155' },
  HH2: { role: 'Coarse (L2)', color: '#334155' },
  LH1: { role: 'Micro-defect (L1)', color: '#2251a8' },
  HL1: { role: 'Micro-defect (L1)', color: '#2251a8' },
  HH1: { role: 'Micro-defect (L1)', color: '#2251a8' },
};

export function MrfagGateChart({
  gates,
  title = 'MR-FAG Subband Gates',
}: MrfagGateChartProps) {
  const { option, peakBand, peakValue, hasValues } = useMemo(() => {
    const values = SUBBAND_ORDER.map((band) => {
      const raw = gates?.[band];
      return typeof raw === 'number' && Number.isFinite(raw) ? raw : 0;
    });

    const anyNonZero = values.some((v) => v > 0);
    let maxIdx = 0;
    for (let i = 1; i < values.length; i += 1) {
      if (values[i] > values[maxIdx]) maxIdx = i;
    }

    const rawMax = Math.max(0.25, ...values.map((v) => v * 1.18));
    const niceMax = Math.min(1, Math.ceil(rawMax * 5) / 5);

    const chartOption: EChartOption = {
      animation: false,
      grid: {
        left: 36,
        right: 12,
        top: 16,
        bottom: 26,
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: '#162235',
        borderColor: '#2a3b56',
        borderWidth: 1,
        textStyle: {
          color: '#f8fafc',
          fontSize: 11,
          fontFamily: '"Cascadia Mono", ui-monospace, SFMono-Regular, Consolas, monospace',
        },
        formatter: (params: unknown) => {
          const item = Array.isArray(params) ? params[0] : params;
          if (!item || typeof item !== 'object') return '';
          const rec = item as { name?: string; value?: number };
          const band = rec.name ?? '';
          const val = typeof rec.value === 'number' ? rec.value : 0;
          const meta = BAND_META[band];
          return `<div style="line-height:1.45"><strong>${band}</strong> · ${meta?.role ?? ''}<br/>weight: ${val.toFixed(4)}</div>`;
        },
      },
      xAxis: {
        type: 'category',
        data: [...SUBBAND_ORDER],
        axisLine: { lineStyle: { color: '#d5dce6' } },
        axisTick: { show: false },
        axisLabel: {
          color: '#334155',
          fontSize: 11,
          fontFamily: '"Cascadia Mono", ui-monospace, SFMono-Regular, Consolas, monospace',
          fontWeight: 600,
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: niceMax,
        interval: niceMax / 4,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: '#edf1f6' } },
        axisLabel: {
          color: '#526074',
          fontSize: 10,
          fontFamily: '"Cascadia Mono", ui-monospace, SFMono-Regular, Consolas, monospace',
          formatter: (val: number) => val.toFixed(2),
        },
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 28,
          data: SUBBAND_ORDER.map((band, idx) => ({
            value: Number(values[idx].toFixed(4)),
            itemStyle: {
              color: BAND_META[band]?.color ?? '#2251a8',
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
      ],
    };

    return {
      option: chartOption,
      peakBand: SUBBAND_ORDER[maxIdx],
      peakValue: values[maxIdx],
      hasValues: Boolean(gates) && anyNonZero,
    };
  }, [gates]);

  return (
    <Card padding="sm" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-[13px] font-semibold text-[var(--ink-primary)]">{title}</h3>
        {hasValues ? (
          <StatusBadge tone="info" mono>
            Peak {peakBand}: {peakValue.toFixed(3)}
          </StatusBadge>
        ) : (
          <StatusBadge tone="neutral">No gate data</StatusBadge>
        )}
      </div>

      <EChartBox
        option={option}
        height={176}
        ariaLabel="MR-FAG 7-band wavelet gate weights bar chart"
      />

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border-hairline)] pt-2 text-[11px] text-[var(--ink-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: '#64748b' }} />
          LL2 approx
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: '#334155' }} />
          L2 coarse (LH2/HL2/HH2)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: '#2251a8' }} />
          L1 micro-defect (LH1/HL1/HH1)
        </span>
      </div>
    </Card>
  );
}
