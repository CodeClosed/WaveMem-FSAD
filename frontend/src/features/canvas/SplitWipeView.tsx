import { useEffect, useRef, type MutableRefObject } from 'react';
import { GripVertical } from 'lucide-react';
import {
  clampPan,
  clampSplitRatio,
  computeDrawRect,
  screenToImageCoords,
  zoomAtPoint,
  type ViewTransform,
} from './canvasMath';
import type { DecodedInspectionAssets } from './useDecodedInspectionAssets';

export interface SplitWipeViewProps {
  assets: DecodedInspectionAssets;
  pixelated: boolean;
  showBinaryMask: boolean;
  transformRef: MutableRefObject<ViewTransform>;
  probeCoordRef: MutableRefObject<{ x: number; y: number } | null>;
  splitRatioRef: MutableRefObject<number>;
  onZoomChange: (zoom: number) => void;
  onProbeMove: (coord: { x: number; y: number } | null) => void;
  scheduleToken: number;
}

export function SplitWipeView({
  assets,
  pixelated,
  showBinaryMask,
  transformRef,
  probeCoordRef,
  splitRatioRef,
  onZoomChange,
  onProbeMove,
  scheduleToken,
}: SplitWipeViewProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dividerRef = useRef<HTMLDivElement | null>(null);
  const splitReadoutRef = useRef<HTMLSpanElement | null>(null);
  const sizeRef = useRef({ w: 0, h: 0 });
  const rafIdRef = useRef<number | null>(null);

  const dimsRef = useRef({ w: assets.width, h: assets.height });
  const pixelatedRef = useRef(pixelated);
  const surfacesRef = assets.surfacesRef;
  const subscribeRepaint = assets.subscribeRepaint;

  useEffect(() => {
    dimsRef.current = { w: assets.width, h: assets.height };
    pixelatedRef.current = pixelated;
  }, [assets.width, assets.height, pixelated]);

  const panDragRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  }>({
    active: false,
    pointerId: -1,
    startX: 0,
    startY: 0,
    startPanX: 0,
    startPanY: 0,
  });

  const wipeDragRef = useRef<{
    active: boolean;
    pointerId: number;
  }>({
    active: false,
    pointerId: -1,
  });

  const syncDividerDom = (ratio: number) => {
    const pct = ratio * 100;
    const rounded = Math.round(pct);
    if (dividerRef.current) {
      dividerRef.current.style.left = `${pct}%`;
      dividerRef.current.setAttribute('aria-valuenow', String(rounded));
    }
    if (splitReadoutRef.current) {
      splitReadoutRef.current.textContent = `${rounded}%`;
    }
  };

  const drawFrameRef = useRef<() => void>(() => {});
  const scheduleDraw = () => {
    if (rafIdRef.current !== null) return;
    rafIdRef.current = window.requestAnimationFrame(() => {
      rafIdRef.current = null;
      drawFrameRef.current();
    });
  };

  useEffect(() => {
    drawFrameRef.current = () => {
      const canvas = canvasRef.current;
      const { w, h } = sizeRef.current;
      const surfaces = surfacesRef.current;
      const iw = dimsRef.current.w;
      const ih = dimsRef.current.h;
      if (!canvas || w <= 0 || h <= 0) return;

      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.round(w * dpr));
      const targetH = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (iw <= 0 || ih <= 0) return;

      const transform = transformRef.current;
      const clampedPan = clampPan(
        transform.panX,
        transform.panY,
        transform.zoom,
        w,
        h,
        iw,
        ih,
      );
      transformRef.current = {
        zoom: transform.zoom,
        panX: clampedPan.panX,
        panY: clampedPan.panY,
      };
      const rect = computeDrawRect(transformRef.current, w, h, iw, ih);
      const splitX = clampSplitRatio(splitRatioRef.current) * w;

      ctx.imageSmoothingEnabled = !pixelatedRef.current;
      ctx.imageSmoothingQuality = pixelatedRef.current ? 'low' : 'high';

      // Left curtain: raw Query Input RGB
      if (surfaces.queryCanvas) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(surfaces.queryCanvas, rect.x, rect.y, rect.width, rect.height);
        ctx.restore();
      }

      // Right curtain: Fused Overlay (or Binary Mask contour overlay)
      if (surfaces.fusedCanvas) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(splitX, 0, Math.max(0, w - splitX), h);
        ctx.clip();
        ctx.drawImage(surfaces.fusedCanvas, rect.x, rect.y, rect.width, rect.height);
        ctx.restore();
      }

      // Subtle hairline crosshair reticle at active pixel probe
      const probe = probeCoordRef.current;
      if (probe && probe.x >= 0 && probe.x < iw && probe.y >= 0 && probe.y < ih) {
        const px = rect.x + ((probe.x + 0.5) / iw) * rect.width;
        const py = rect.y + ((probe.y + 0.5) / ih) * rect.height;

        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(px) + 0.5, Math.max(0, rect.y));
        ctx.lineTo(Math.round(px) + 0.5, Math.min(h, rect.y + rect.height));
        ctx.moveTo(Math.max(0, rect.x), Math.round(py) + 0.5);
        ctx.lineTo(Math.min(w, rect.x + rect.width), Math.round(py) + 0.5);
        ctx.stroke();

        ctx.strokeStyle = 'rgba(22, 34, 53, 0.72)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(Math.round(px) + 0.5, Math.max(0, rect.y));
        ctx.lineTo(Math.round(px) + 0.5, Math.min(h, rect.y + rect.height));
        ctx.moveTo(Math.max(0, rect.x), Math.round(py) + 0.5);
        ctx.lineTo(Math.min(w, rect.x + rect.width), Math.round(py) + 0.5);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(px - 4, py - 4, 8, 8);
        ctx.restore();
      }
    };
  }, [probeCoordRef, splitRatioRef, surfacesRef, transformRef]);

  useEffect(() => {
    syncDividerDom(splitRatioRef.current);
    const unsubscribe = subscribeRepaint(scheduleDraw);
    scheduleDraw();
    return unsubscribe;
  }, [subscribeRepaint, pixelated, scheduleToken, splitRatioRef]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;

    const initialRect = el.getBoundingClientRect();
    sizeRef.current = { w: initialRect.width, h: initialRect.height };
    syncDividerDom(splitRatioRef.current);

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        sizeRef.current = {
          w: entry.contentRect.width,
          h: entry.contentRect.height,
        };
      }
      scheduleDraw();
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, [splitRatioRef]);

  // Non-passive wheel listener for zoom toward cursor.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;

    const onWheel = (e: WheelEvent) => {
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
    return () => el.removeEventListener('wheel', onWheel);
  }, [onZoomChange, transformRef]);

  const updateSplitFromClientX = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = clampSplitRatio((clientX - rect.left) / rect.width);
    splitRatioRef.current = next;
    syncDividerDom(next);
    scheduleDraw();
  };

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || wipeDragRef.current.active) return;
    if (transformRef.current.zoom <= 1) return;

    e.currentTarget.setPointerCapture(e.pointerId);
    panDragRef.current = {
      active: true,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startPanX: transformRef.current.panX,
      startPanY: transformRef.current.panY,
    };
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (wipeDragRef.current.active) {
      updateSplitFromClientX(e.clientX);
      return;
    }

    const rect = e.currentTarget.getBoundingClientRect();
    const pan = panDragRef.current;
    if (pan.active && pan.pointerId === e.pointerId) {
      const clamped = clampPan(
        pan.startPanX + (e.clientX - pan.startX),
        pan.startPanY + (e.clientY - pan.startY),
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

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const pan = panDragRef.current;
    if (pan.active && pan.pointerId === e.pointerId) {
      pan.active = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handleStagePointerLeave = () => {
    if (panDragRef.current.active || wipeDragRef.current.active) return;
    probeCoordRef.current = null;
    onProbeMove(null);
    scheduleDraw();
  };

  const handleDividerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    e.currentTarget.focus();
    wipeDragRef.current = { active: true, pointerId: e.pointerId };
    updateSplitFromClientX(e.clientX);
  };

  const handleDividerPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!wipeDragRef.current.active || wipeDragRef.current.pointerId !== e.pointerId) return;
    e.stopPropagation();
    updateSplitFromClientX(e.clientX);
  };

  const handleDividerPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (wipeDragRef.current.active && wipeDragRef.current.pointerId === e.pointerId) {
      e.stopPropagation();
      wipeDragRef.current.active = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handleDividerKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 0.1 : 0.02;
    let next: number | null = null;
    if (e.key === 'ArrowLeft') next = splitRatioRef.current - step;
    else if (e.key === 'ArrowRight') next = splitRatioRef.current + step;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = 1;

    if (next !== null) {
      e.preventDefault();
      const clamped = clampSplitRatio(next);
      splitRatioRef.current = clamped;
      syncDividerDom(clamped);
      scheduleDraw();
    }
  };

  return (
    <div className="p-3">
      <div className="overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-plate)]">
        <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--surface-inset)] px-3 py-1.5 text-[11px] font-medium text-[var(--ink-secondary)]">
          <span>Left: Raw Query RGB</span>
          <span className="tabular-nums-mono text-[var(--ink-muted)]">
            Split: <strong ref={splitReadoutRef} className="font-semibold text-[var(--ink-primary)]">50%</strong>
          </span>
          <span>Right: {showBinaryMask ? 'Overlay + Binary Mask' : 'Fused Overlay'}</span>
        </div>

        <div
          ref={stageRef}
          className="plate-grid-bg relative mx-auto h-[420px] w-full max-w-[780px] cursor-crosshair overflow-hidden select-none active:cursor-grabbing sm:h-[460px]"
          style={{ touchAction: 'none' }}
          onPointerDown={handleStagePointerDown}
          onPointerMove={handleStagePointerMove}
          onPointerUp={handleStagePointerUp}
          onPointerCancel={handleStagePointerUp}
          onPointerLeave={handleStagePointerLeave}
        >
          <canvas
            ref={canvasRef}
            aria-label="Comparison split-wipe localization canvas"
            className="block h-full w-full"
          />

          {/* Compact plate labels inside viewport corners */}
          <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-[3px] border border-white/25 bg-[rgba(14,23,38,0.78)] px-2 py-0.5 text-[11px] font-medium text-white">
            Query Input
          </div>
          <div className="pointer-events-none absolute top-2.5 right-2.5 rounded-[3px] border border-white/25 bg-[rgba(14,23,38,0.78)] px-2 py-0.5 text-[11px] font-medium text-white">
            {showBinaryMask ? 'Fused + Mask' : 'Fused Overlay'}
          </div>

          {/* Accessible draggable vertical split-wipe divider */}
          <div
            ref={dividerRef}
            role="separator"
            tabIndex={0}
            aria-orientation="vertical"
            aria-label="Comparison split divider"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={50}
            className="group absolute inset-y-0 z-10 flex w-6 -translate-x-1/2 cursor-ew-resize items-center justify-center focus-visible:outline-2 focus-visible:outline-offset-0 focus-visible:outline-[var(--accent-primary)]"
            style={{ left: '50%', touchAction: 'none' }}
            onPointerDown={handleDividerPointerDown}
            onPointerMove={handleDividerPointerMove}
            onPointerUp={handleDividerPointerUp}
            onPointerCancel={handleDividerPointerUp}
            onKeyDown={handleDividerKeyDown}
          >
            <div className="h-full w-[2px] bg-white shadow-[0_0_0_1px_rgba(14,23,38,0.55)]" />
            <div className="absolute flex h-8 w-5 items-center justify-center rounded-[var(--radius-sm)] border border-[var(--surface-shell)] bg-[var(--surface-plate)] text-[var(--surface-shell)] shadow-[0_2px_6px_rgba(14,23,38,0.28)] transition-transform duration-150 group-hover:scale-105">
              <GripVertical className="h-3.5 w-3.5" aria-hidden="true" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
