import { useEffect, useRef, type MutableRefObject } from 'react';
import { EyeOff } from 'lucide-react';
import {
  clampPan,
  computeDrawRect,
  screenToImageCoords,
  zoomAtPoint,
  type ViewTransform,
} from './canvasMath';
import type { DecodedInspectionAssets } from './useDecodedInspectionAssets';

export interface QuadCanvasViewProps {
  assets: DecodedInspectionAssets;
  pixelated: boolean;
  hasFreqMap: boolean;
  transformRef: MutableRefObject<ViewTransform>;
  probeCoordRef: MutableRefObject<{ x: number; y: number } | null>;
  onZoomChange: (zoom: number) => void;
  onProbeMove: (coord: { x: number; y: number } | null) => void;
  scheduleToken: number;
}

type PanelKey = 'query' | 'spatial' | 'freq' | 'fused';

interface PanelMeta {
  key: PanelKey;
  title: string;
  tag: string;
}

const PANELS: readonly PanelMeta[] = [
  { key: 'query', title: 'Query Input', tag: 'RGB' },
  { key: 'spatial', title: 'Spatial Backbone', tag: 'DINOv2' },
  { key: 'freq', title: 'Gated Wavelet', tag: 'MR-FAG' },
  { key: 'fused', title: 'Fused Overlay', tag: 'WaveMem' },
];

export function QuadCanvasView({
  assets,
  pixelated,
  hasFreqMap,
  transformRef,
  probeCoordRef,
  onZoomChange,
  onProbeMove,
  scheduleToken,
}: QuadCanvasViewProps) {
  const containerRefs = useRef<Record<PanelKey, HTMLDivElement | null>>({
    query: null,
    spatial: null,
    freq: null,
    fused: null,
  });
  const canvasRefs = useRef<Record<PanelKey, HTMLCanvasElement | null>>({
    query: null,
    spatial: null,
    freq: null,
    fused: null,
  });
  const sizesRef = useRef<Record<PanelKey, { w: number; h: number }>>({
    query: { w: 0, h: 0 },
    spatial: { w: 0, h: 0 },
    freq: { w: 0, h: 0 },
    fused: { w: 0, h: 0 },
  });

  const rafIdRef = useRef<number | null>(null);
  const dimsRef = useRef({ w: assets.width, h: assets.height });
  const pixelatedRef = useRef(pixelated);
  const surfacesRef = assets.surfacesRef;
  const subscribeRepaint = assets.subscribeRepaint;

  const drawFrameRef = useRef<() => void>(() => {});
  const scheduleDraw = () => {
    if (rafIdRef.current !== null) return;
    rafIdRef.current = window.requestAnimationFrame(() => {
      rafIdRef.current = null;
      drawFrameRef.current();
    });
  };

  useEffect(() => {
    dimsRef.current = { w: assets.width, h: assets.height };
    pixelatedRef.current = pixelated;
  }, [assets.width, assets.height, pixelated]);

  const dragStateRef = useRef<{
    active: boolean;
    panel: PanelKey | null;
    pointerId: number;
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  }>({
    active: false,
    panel: null,
    pointerId: -1,
    startX: 0,
    startY: 0,
    startPanX: 0,
    startPanY: 0,
  });

  useEffect(() => {
    drawFrameRef.current = () => {
      const surfaces = surfacesRef.current;
      const transform = transformRef.current;
      const probe = probeCoordRef.current;
      const dpr = window.devicePixelRatio || 1;
      const iw = dimsRef.current.w;
      const ih = dimsRef.current.h;

      for (const meta of PANELS) {
        const canvas = canvasRefs.current[meta.key];
        const size = sizesRef.current[meta.key];
        if (!canvas || size.w <= 0 || size.h <= 0) continue;

        const targetW = Math.max(1, Math.round(size.w * dpr));
        const targetH = Math.max(1, Math.round(size.h * dpr));
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        const ctx = canvas.getContext('2d');
        if (!ctx) continue;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, size.w, size.h);

        let source: HTMLCanvasElement | null = null;
        if (meta.key === 'query') source = surfaces.queryCanvas;
        else if (meta.key === 'spatial') source = surfaces.spatialCanvas;
        else if (meta.key === 'freq') source = surfaces.freqCanvas;
        else source = surfaces.fusedCanvas;

        if (!source || iw <= 0 || ih <= 0) continue;

        const clampedPan = clampPan(
          transform.panX,
          transform.panY,
          transform.zoom,
          size.w,
          size.h,
          iw,
          ih,
        );
        const rect = computeDrawRect(
          { zoom: transform.zoom, panX: clampedPan.panX, panY: clampedPan.panY },
          size.w,
          size.h,
          iw,
          ih,
        );
        ctx.imageSmoothingEnabled = !pixelatedRef.current;
        ctx.imageSmoothingQuality = pixelatedRef.current ? 'low' : 'high';
        ctx.drawImage(source, rect.x, rect.y, rect.width, rect.height);

        // Synchronized crisp hairline crosshair across all 4 plates when probing.
        if (probe && probe.x >= 0 && probe.x < iw && probe.y >= 0 && probe.y < ih) {
          const px = rect.x + ((probe.x + 0.5) / iw) * rect.width;
          const py = rect.y + ((probe.y + 0.5) / ih) * rect.height;

          ctx.save();
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(Math.round(px) + 0.5, Math.max(0, rect.y));
          ctx.lineTo(Math.round(px) + 0.5, Math.min(size.h, rect.y + rect.height));
          ctx.moveTo(Math.max(0, rect.x), Math.round(py) + 0.5);
          ctx.lineTo(Math.min(size.w, rect.x + rect.width), Math.round(py) + 0.5);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(22, 34, 53, 0.72)';
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.round(px) + 0.5, Math.max(0, rect.y));
          ctx.lineTo(Math.round(px) + 0.5, Math.min(size.h, rect.y + rect.height));
          ctx.moveTo(Math.max(0, rect.x), Math.round(py) + 0.5);
          ctx.lineTo(Math.min(size.w, rect.x + rect.width), Math.round(py) + 0.5);
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(px - 3, py - 3, 6, 6);
          ctx.restore();
        }
      }
    };
  }, [probeCoordRef, surfacesRef, transformRef]);

  // Subscribe to offscreen surface repaints (no React re-render churn on slider scrub).
  useEffect(() => {
    const unsubscribe = subscribeRepaint(scheduleDraw);
    scheduleDraw();
    return unsubscribe;
  }, [subscribeRepaint, pixelated, scheduleToken]);

  // Observe panel container sizes for responsive DPR-crisp canvas backing stores.
  useEffect(() => {
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const key = (entry.target as HTMLElement).dataset.panelKey as PanelKey | undefined;
        if (!key) continue;
        sizesRef.current[key] = {
          w: entry.contentRect.width,
          h: entry.contentRect.height,
        };
      }
      scheduleDraw();
    });

    for (const meta of PANELS) {
      const el = containerRefs.current[meta.key];
      if (el) {
        const rect = el.getBoundingClientRect();
        sizesRef.current[meta.key] = { w: rect.width, h: rect.height };
        observer.observe(el);
      }
    }

    return () => {
      observer.disconnect();
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, []);

  // Attach non-passive wheel listeners for smooth zoom-toward-cursor.
  useEffect(() => {
    const cleanups: Array<() => void> = [];

    for (const meta of PANELS) {
      const el = containerRefs.current[meta.key];
      if (!el) continue;

      const onWheel = (e: WheelEvent) => {
        if (meta.key === 'freq' && !hasFreqMap) return;
        e.preventDefault();
        const rect = el.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        const next = zoomAtPoint(
          transformRef.current,
          transformRef.current.zoom * factor,
          px,
          py,
          rect.width,
          rect.height,
          dimsRef.current.w,
          dimsRef.current.h,
        );
        transformRef.current = next;
        onZoomChange(next.zoom);
        scheduleDraw();
      };

      el.addEventListener('wheel', onWheel, { passive: false });
      cleanups.push(() => el.removeEventListener('wheel', onWheel));
    }

    return () => {
      for (const fn of cleanups) fn();
    };
  }, [hasFreqMap, onZoomChange, transformRef]);

  const handlePointerDown = (key: PanelKey, e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if (key === 'freq' && !hasFreqMap) return;
    if (transformRef.current.zoom <= 1) return;

    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      active: true,
      panel: key,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startPanX: transformRef.current.panX,
      startPanY: transformRef.current.panY,
    };
  };

  const handlePointerMove = (key: PanelKey, e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const drag = dragStateRef.current;

    if (drag.active && drag.panel === key && drag.pointerId === e.pointerId) {
      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      const clamped = clampPan(
        drag.startPanX + dx,
        drag.startPanY + dy,
        transformRef.current.zoom,
        rect.width,
        rect.height,
        dimsRef.current.w,
        dimsRef.current.h,
      );
      transformRef.current = {
        zoom: transformRef.current.zoom,
        panX: clamped.panX,
        panY: clamped.panY,
      };
      scheduleDraw();
      return;
    }

    if (key === 'freq' && !hasFreqMap) return;

    const coord = screenToImageCoords(
      e.clientX - rect.left,
      e.clientY - rect.top,
      transformRef.current,
      rect.width,
      rect.height,
      dimsRef.current.w,
      dimsRef.current.h,
    );
    probeCoordRef.current = coord;
    onProbeMove(coord);
    scheduleDraw();
  };

  const handlePointerUp = (key: PanelKey, e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (drag.active && drag.panel === key && drag.pointerId === e.pointerId) {
      drag.active = false;
      drag.panel = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handlePointerLeave = () => {
    if (dragStateRef.current.active) return;
    probeCoordRef.current = null;
    onProbeMove(null);
    scheduleDraw();
  };

  return (
    <div className="grid grid-cols-1 gap-3 p-3 sm:grid-cols-2 lg:grid-cols-4">
      {PANELS.map((panel) => {
        const isDisabledFreq = panel.key === 'freq' && !hasFreqMap;

        return (
          <figure
            key={panel.key}
            className="flex flex-col overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-plate)]"
          >
            <figcaption className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--surface-inset)] px-2.5 py-1.5">
              <span className="truncate text-[12px] font-semibold text-[var(--ink-primary)]">
                {panel.title}
              </span>
              <span className="tabular-nums-mono rounded-[3px] border border-[var(--border-hairline)] bg-[var(--surface-plate)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-muted)]">
                {panel.tag}
              </span>
            </figcaption>

            <div
              ref={(el) => {
                containerRefs.current[panel.key] = el;
              }}
              data-panel-key={panel.key}
              className={`plate-grid-bg relative aspect-square w-full overflow-hidden select-none ${
                isDisabledFreq
                  ? 'cursor-default'
                  : 'cursor-crosshair active:cursor-grabbing'
              }`}
              style={{ touchAction: 'none' }}
              onPointerDown={(e) => handlePointerDown(panel.key, e)}
              onPointerMove={(e) => handlePointerMove(panel.key, e)}
              onPointerUp={(e) => handlePointerUp(panel.key, e)}
              onPointerCancel={(e) => handlePointerUp(panel.key, e)}
              onPointerLeave={handlePointerLeave}
            >
              {isDisabledFreq ? (
                <div className="flex h-full w-full flex-col items-center justify-center gap-2 px-4 text-center">
                  <div className="flex h-9 w-9 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface-plate)] text-[var(--ink-muted)]">
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  </div>
                  <div className="text-[12px] font-semibold text-[var(--ink-secondary)]">
                    Gate disabled
                  </div>
                  <p className="text-[11px] leading-snug text-[var(--ink-muted)]">
                    Spatial-only checkpoint without MR-FAG frequency gating.
                  </p>
                </div>
              ) : (
                <canvas
                  ref={(el) => {
                    canvasRefs.current[panel.key] = el;
                  }}
                  aria-label={panel.title}
                  className="block h-full w-full"
                />
              )}
            </div>
          </figure>
        );
      })}
    </div>
  );
}
