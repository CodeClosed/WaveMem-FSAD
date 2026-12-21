import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Grid2X2,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { Button, SegmentedControl, StatusBadge } from '../../components';
import { buildInfernoCssGradient } from '../../lib/colormap';
import type { LocalizationCanvasProps } from '../../types/api';
import { STRESS_MODES } from '../../types/api';
import {
  INITIAL_VIEW_TRANSFORM,
  MAX_ZOOM,
  MIN_ZOOM,
  clampZoom,
  samplePixelProbe,
  type ViewTransform,
} from './canvasMath';
import { PixelProbeHud, type PixelProbeHudHandle } from './PixelProbeHud';
import { QuadCanvasView } from './QuadCanvasView';
import { SplitWipeView } from './SplitWipeView';
import { useDecodedInspectionAssets } from './useDecodedInspectionAssets';

type CanvasViewMode = 'quad' | 'split';

const VIEW_OPTIONS = [
  { value: 'quad' as const, label: '4-Panel Quad', icon: <Grid2X2 className="h-3.5 w-3.5" aria-hidden="true" /> },
  { value: 'split' as const, label: 'Focus + Split-Wipe', icon: <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" /> },
];

const ZOOM_STEP = 1.5;

export function LocalizationCanvas({
  queryPngB64,
  pixelMap,
  spatialMap,
  freqMap,
  threshold,
  opacity,
  showBinaryMask,
  queryLabel,
  stressMode,
}: LocalizationCanvasProps) {
  const [viewMode, setViewMode] = useState<CanvasViewMode>('quad');
  const [pixelated, setPixelated] = useState(false);
  const [scheduleToken, setScheduleToken] = useState(0);

  // Hot interaction state lives strictly in refs to avoid React re-render churn at 60fps.
  const transformRef = useRef<ViewTransform>({ ...INITIAL_VIEW_TRANSFORM });
  const splitRatioRef = useRef(0.5);
  const probeCoordRef = useRef<{ x: number; y: number } | null>(null);
  const zoomReadoutRef = useRef<HTMLSpanElement | null>(null);
  const probeHudRef = useRef<PixelProbeHudHandle | null>(null);

  const assets = useDecodedInspectionAssets({
    queryPngB64,
    pixelMap,
    spatialMap,
    freqMap,
    threshold,
    opacity,
    showBinaryMask,
  });

  const mapsRef = useRef(assets.maps);
  const thresholdRef = useRef(threshold);
  useEffect(() => {
    mapsRef.current = assets.maps;
    thresholdRef.current = threshold;
  }, [assets.maps, threshold]);

  const infernoGradient = useMemo(() => buildInfernoCssGradient(), []);
  const stressLabel = useMemo(
    () => STRESS_MODES.find((m) => m.value === stressMode)?.label ?? stressMode,
    [stressMode],
  );

  const syncZoomReadout = useCallback((zoom: number) => {
    if (zoomReadoutRef.current) {
      zoomReadoutRef.current.textContent = `${zoom.toFixed(1)}×`;
    }
  }, []);

  const handleProbeMove = useCallback((coord: { x: number; y: number } | null) => {
    if (!coord || !mapsRef.current) {
      probeHudRef.current?.update(null);
      return;
    }
    const sample = samplePixelProbe(coord.x, coord.y, mapsRef.current, thresholdRef.current);
    probeHudRef.current?.update(sample);
  }, []);

  // Refresh active probe readout if threshold or decoded maps change while cursor rests on image.
  useEffect(() => {
    if (probeCoordRef.current) {
      handleProbeMove(probeCoordRef.current);
    } else {
      probeHudRef.current?.update(null);
    }
  }, [assets.maps, threshold, handleProbeMove]);

  // Keep zoom label aligned after viewMode switch.
  useEffect(() => {
    syncZoomReadout(transformRef.current.zoom);
  }, [viewMode, syncZoomReadout]);

  const applyButtonZoom = (nextZoomRaw: number) => {
    const nextZoom = clampZoom(nextZoomRaw);
    const prev = transformRef.current;
    if (nextZoom <= MIN_ZOOM) {
      transformRef.current = { zoom: MIN_ZOOM, panX: 0, panY: 0 };
    } else {
      const ratio = nextZoom / prev.zoom;
      transformRef.current = {
        zoom: nextZoom,
        panX: prev.panX * ratio,
        panY: prev.panY * ratio,
      };
    }
    syncZoomReadout(transformRef.current.zoom);
    setScheduleToken((t) => t + 1);
  };

  const handleReset = () => {
    transformRef.current = { ...INITIAL_VIEW_TRANSFORM };
    syncZoomReadout(MIN_ZOOM);
    setScheduleToken((t) => t + 1);
  };

  const coveragePct = (assets.maskCoverage * 100).toFixed(1);
  const hasFreqMap = freqMap !== null;

  return (
    <section
      aria-label="Localization workbench canvas"
      className="registration-frame overflow-hidden"
    >
      {/* Top toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--surface-plate)] px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <SegmentedControl
            options={VIEW_OPTIONS}
            value={viewMode}
            onChange={setViewMode}
            ariaLabel="Canvas view mode"
            size="sm"
          />

          <div className="flex items-center gap-1 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] p-0.5">
            <Button
              variant="ghost"
              size="sm"
              className="h-7 w-7 px-0"
              aria-label="Zoom out"
              onClick={() => applyButtonZoom(transformRef.current.zoom / ZOOM_STEP)}
            >
              <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
            <span
              ref={zoomReadoutRef}
              aria-label="Current zoom level"
              className="tabular-nums-mono min-w-[42px] text-center text-[12px] font-semibold text-[var(--ink-primary)]"
            >
              {`${MIN_ZOOM.toFixed(1)}×`}
            </span>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 w-7 px-0"
              aria-label="Zoom in"
              onClick={() => applyButtonZoom(transformRef.current.zoom * ZOOM_STEP)}
            >
              <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-2 text-[11px]"
              leftIcon={<RotateCcw className="h-3 w-3" aria-hidden="true" />}
              onClick={handleReset}
            >
              Reset 1:1
            </Button>
          </div>

          <button
            type="button"
            aria-pressed={pixelated}
            onClick={() => setPixelated((p) => !p)}
            className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 text-[12px] font-medium whitespace-nowrap transition-[background-color,border-color,color] duration-150 ${
              pixelated
                ? 'border-[var(--accent-primary)] bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]'
                : 'border-[var(--border-hairline)] bg-[var(--surface-plate)] text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)]'
            }`}
          >
            <ScanSearch className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Nearest-neighbor</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge
            tone={assets.maskCoverage > 0 ? 'anomaly' : 'normal'}
            mono
          >
            {`Mask ${coveragePct}%`}
          </StatusBadge>
          <StatusBadge tone="neutral" mono>
            {`${pixelMap.width}×${pixelMap.height}`}
          </StatusBadge>
          {stressMode !== 'clean' ? (
            <StatusBadge tone="warning">{stressLabel}</StatusBadge>
          ) : null}
        </div>
      </div>

      {/* Main viewport */}
      {assets.error ? (
        <div
          role="alert"
          className="flex h-[280px] flex-col items-center justify-center gap-2 px-6 text-center"
        >
          <AlertCircle className="h-5 w-5 text-[var(--status-anomaly)]" aria-hidden="true" />
          <p className="text-[13px] font-semibold text-[var(--ink-primary)]">
            Unable to render localization maps
          </p>
          <p className="max-w-md text-[12px] text-[var(--ink-muted)]">{assets.error}</p>
        </div>
      ) : viewMode === 'quad' ? (
        <QuadCanvasView
          assets={assets}
          pixelated={pixelated}
          hasFreqMap={hasFreqMap}
          transformRef={transformRef}
          probeCoordRef={probeCoordRef}
          onZoomChange={syncZoomReadout}
          onProbeMove={handleProbeMove}
          scheduleToken={scheduleToken}
        />
      ) : (
        <SplitWipeView
          assets={assets}
          pixelated={pixelated}
          showBinaryMask={showBinaryMask}
          transformRef={transformRef}
          probeCoordRef={probeCoordRef}
          splitRatioRef={splitRatioRef}
          onZoomChange={syncZoomReadout}
          onProbeMove={handleProbeMove}
          scheduleToken={scheduleToken}
        />
      )}

      {/* Imperative pixel probe HUD */}
      <PixelProbeHud ref={probeHudRef} hasFreqMap={hasFreqMap} threshold={threshold} />

      {/* Compact legend & specimen caption footer */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-hairline)] bg-[var(--surface-plate)] px-3 py-2 text-[11px] text-[var(--ink-muted)]">
        <div className="flex items-center gap-2 min-w-0">
          <span className="truncate font-medium text-[var(--ink-secondary)]" title={queryLabel}>
            {queryLabel}
          </span>
          <span aria-hidden="true">·</span>
          <span className="whitespace-nowrap">
            {`Scroll to zoom (${MIN_ZOOM}×–${MAX_ZOOM}×), drag to pan`}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span className="tabular-nums-mono">{pixelMap.min_val.toFixed(2)}</span>
          <div
            aria-label="Inferno colormap scale"
            className="h-2.5 w-28 rounded-[2px] border border-[var(--border-hairline)]"
            style={{ background: infernoGradient }}
          />
          <span className="tabular-nums-mono">{pixelMap.max_val.toFixed(2)}</span>
        </div>
      </div>
    </section>
  );
}
