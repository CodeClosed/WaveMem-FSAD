import { forwardRef, useImperativeHandle, useRef } from 'react';
import { Crosshair } from 'lucide-react';
import type { PixelProbeSample } from './canvasMath';

export interface PixelProbeHudHandle {
  update: (sample: PixelProbeSample | null) => void;
}

export interface PixelProbeHudProps {
  hasFreqMap: boolean;
  threshold: number;
}

function formatZ(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return '—';
  return val.toFixed(3);
}

/**
 * High-frequency pixel probe readout strip.
 * All hover updates mutate text nodes imperatively via refs so pointer scrubbing
 * never triggers React re-renders.
 */
export const PixelProbeHud = forwardRef<PixelProbeHudHandle, PixelProbeHudProps>(
  function PixelProbeHud({ hasFreqMap, threshold }, ref) {
    const coordRef = useRef<HTMLSpanElement | null>(null);
    const pixelZRef = useRef<HTMLSpanElement | null>(null);
    const spatialZRef = useRef<HTMLSpanElement | null>(null);
    const freqZRef = useRef<HTMLSpanElement | null>(null);
    const verdictRef = useRef<HTMLSpanElement | null>(null);

    useImperativeHandle(
      ref,
      () => ({
        update(sample: PixelProbeSample | null) {
          if (!sample) {
            if (coordRef.current) coordRef.current.textContent = '—, —';
            if (pixelZRef.current) pixelZRef.current.textContent = '—';
            if (spatialZRef.current) spatialZRef.current.textContent = '—';
            if (freqZRef.current) freqZRef.current.textContent = hasFreqMap ? '—' : 'Off';
            if (verdictRef.current) {
              verdictRef.current.textContent = 'Hover to probe';
              verdictRef.current.style.backgroundColor = 'var(--surface-subtle)';
              verdictRef.current.style.color = 'var(--ink-muted)';
              verdictRef.current.style.borderColor = 'var(--border-hairline)';
            }
            return;
          }

          if (coordRef.current) {
            coordRef.current.textContent = `${sample.x}, ${sample.y}`;
          }
          if (pixelZRef.current) {
            pixelZRef.current.textContent = formatZ(sample.pixelZ);
          }
          if (spatialZRef.current) {
            spatialZRef.current.textContent = formatZ(sample.spatialZ);
          }
          if (freqZRef.current) {
            freqZRef.current.textContent = hasFreqMap ? formatZ(sample.freqZ) : 'Off';
          }
          if (verdictRef.current) {
            if (sample.aboveThreshold) {
              verdictRef.current.textContent = `ANOMALY ≥ ${threshold.toFixed(2)}`;
              verdictRef.current.style.backgroundColor = 'var(--status-anomaly-soft)';
              verdictRef.current.style.color = 'var(--status-anomaly)';
              verdictRef.current.style.borderColor = 'var(--status-anomaly-border)';
            } else {
              verdictRef.current.textContent = `NOMINAL < ${threshold.toFixed(2)}`;
              verdictRef.current.style.backgroundColor = 'var(--status-normal-soft)';
              verdictRef.current.style.color = 'var(--status-normal)';
              verdictRef.current.style.borderColor = 'var(--status-normal-border)';
            }
          }
        },
      }),
      [hasFreqMap, threshold],
    );

    return (
      <div
        role="status"
        aria-live="off"
        aria-label="Pixel probe readout"
        className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-t border-[var(--border-hairline)] bg-[var(--surface-inset)] px-3 py-2 text-[12px]"
      >
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <div className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <Crosshair className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true" />
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">PX</span>
            <span
              ref={coordRef}
              className="tabular-nums-mono inline-block min-w-[68px] font-semibold text-[var(--ink-primary)]"
            >
              —, —
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Fused z</span>
            <span
              ref={pixelZRef}
              className="tabular-nums-mono inline-block min-w-[46px] font-semibold text-[var(--ink-primary)]"
            >
              —
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Spatial z</span>
            <span
              ref={spatialZRef}
              className="tabular-nums-mono inline-block min-w-[46px] font-medium text-[var(--ink-secondary)]"
            >
              —
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Freq z</span>
            <span
              ref={freqZRef}
              className="tabular-nums-mono inline-block min-w-[46px] font-medium text-[var(--ink-secondary)]"
            >
              {hasFreqMap ? '—' : 'Off'}
            </span>
          </div>
        </div>

        <span
          ref={verdictRef}
          className="tabular-nums-mono inline-flex items-center rounded-[var(--radius-sm)] border px-2 py-0.5 text-[11px] font-semibold leading-4 whitespace-nowrap"
          style={{
            backgroundColor: 'var(--surface-subtle)',
            color: 'var(--ink-muted)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          Hover to probe
        </span>
      </div>
    );
  },
);
