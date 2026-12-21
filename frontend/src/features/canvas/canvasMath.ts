export const MIN_ZOOM = 1;
export const MAX_ZOOM = 8;

export interface ViewTransform {
  zoom: number;
  panX: number;
  panY: number;
}

export interface ImageRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ProbeMaps {
  width: number;
  height: number;
  pixelData: Float32Array;
  spatialData: Float32Array;
  freqData: Float32Array | null;
}

export interface PixelProbeSample {
  x: number;
  y: number;
  pixelZ: number;
  spatialZ: number;
  freqZ: number | null;
  aboveThreshold: boolean;
}

export const INITIAL_VIEW_TRANSFORM: ViewTransform = {
  zoom: MIN_ZOOM,
  panX: 0,
  panY: 0,
};

export function clampZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return MIN_ZOOM;
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
}

export function clampSplitRatio(ratio: number): number {
  if (!Number.isFinite(ratio)) return 0.5;
  return Math.min(1, Math.max(0, ratio));
}

/**
 * Computes the drawn rectangle for an image fitted ("contain") inside a viewport
 * and transformed by centered-origin `zoom` and `panX`/`panY` offsets (in CSS pixels).
 */
export function computeDrawRect(
  transform: ViewTransform,
  viewportWidth: number,
  viewportHeight: number,
  imageWidth: number,
  imageHeight: number,
): ImageRect {
  if (viewportWidth <= 0 || viewportHeight <= 0 || imageWidth <= 0 || imageHeight <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const baseScale = Math.min(viewportWidth / imageWidth, viewportHeight / imageHeight);
  const width = imageWidth * baseScale * transform.zoom;
  const height = imageHeight * baseScale * transform.zoom;
  const x = (viewportWidth - width) / 2 + transform.panX;
  const y = (viewportHeight - height) / 2 + transform.panY;
  return { x, y, width, height };
}

/**
 * Clamps pan offsets so the zoomed image never separates from the viewport edges.
 * When `imageWidth`/`imageHeight` are omitted, the image is assumed to match the viewport aspect.
 */
export function clampPan(
  panX: number,
  panY: number,
  zoom: number,
  viewportWidth: number,
  viewportHeight: number,
  imageWidth?: number,
  imageHeight?: number,
): { panX: number; panY: number } {
  const safeZoom = clampZoom(zoom);
  if (safeZoom <= MIN_ZOOM || viewportWidth <= 0 || viewportHeight <= 0) {
    return { panX: 0, panY: 0 };
  }

  const iw = imageWidth && imageWidth > 0 ? imageWidth : viewportWidth;
  const ih = imageHeight && imageHeight > 0 ? imageHeight : viewportHeight;
  const baseScale = Math.min(viewportWidth / iw, viewportHeight / ih);
  const drawnW = iw * baseScale * safeZoom;
  const drawnH = ih * baseScale * safeZoom;

  const maxPanX = Math.max(0, (drawnW - viewportWidth) / 2);
  const maxPanY = Math.max(0, (drawnH - viewportHeight) / 2);

  const safePanX = Number.isFinite(panX) ? Math.min(maxPanX, Math.max(-maxPanX, panX)) : 0;
  const safePanY = Number.isFinite(panY) ? Math.min(maxPanY, Math.max(-maxPanY, panY)) : 0;

  return {
    panX: safePanX === 0 ? 0 : safePanX,
    panY: safePanY === 0 ? 0 : safePanY,
  };
}

/**
 * Zooms toward a pointer coordinate in viewport space so the underlying image pixel stays anchored.
 */
export function zoomAtPoint(
  current: ViewTransform,
  nextZoomRaw: number,
  pointerX: number,
  pointerY: number,
  viewportWidth: number,
  viewportHeight: number,
  imageWidth?: number,
  imageHeight?: number,
): ViewTransform {
  const nextZoom = clampZoom(nextZoomRaw);
  if (nextZoom === current.zoom) {
    return current;
  }
  if (nextZoom <= MIN_ZOOM) {
    return { zoom: MIN_ZOOM, panX: 0, panY: 0 };
  }

  const cx = viewportWidth / 2;
  const cy = viewportHeight / 2;
  const ratio = nextZoom / current.zoom;
  const dx = pointerX - cx;
  const dy = pointerY - cy;

  const rawPanX = dx - (dx - current.panX) * ratio;
  const rawPanY = dy - (dy - current.panY) * ratio;

  const clamped = clampPan(
    rawPanX,
    rawPanY,
    nextZoom,
    viewportWidth,
    viewportHeight,
    imageWidth,
    imageHeight,
  );

  return {
    zoom: nextZoom,
    panX: clamped.panX,
    panY: clamped.panY,
  };
}

/**
 * Maps viewport CSS coordinates to integer image pixel coordinates `[0, imageWidth) x [0, imageHeight)`.
 * Returns `null` when outside the rendered image bounds.
 */
export function screenToImageCoords(
  screenX: number,
  screenY: number,
  transform: ViewTransform,
  viewportWidth: number,
  viewportHeight: number,
  imageWidth: number,
  imageHeight: number,
): { x: number; y: number } | null {
  const rect = computeDrawRect(transform, viewportWidth, viewportHeight, imageWidth, imageHeight);
  if (rect.width <= 0 || rect.height <= 0) {
    return null;
  }

  const relX = (screenX - rect.x) / rect.width;
  const relY = (screenY - rect.y) / rect.height;

  if (relX < 0 || relX >= 1 || relY < 0 || relY >= 1) {
    return null;
  }

  const x = Math.floor(relX * imageWidth);
  const y = Math.floor(relY * imageHeight);

  if (x < 0 || x >= imageWidth || y < 0 || y >= imageHeight) {
    return null;
  }

  return { x, y };
}

/**
 * Samples fused, spatial, and optional frequency z-scores at integer image coordinate `(x, y)`.
 */
export function samplePixelProbe(
  x: number,
  y: number,
  maps: ProbeMaps,
  threshold: number,
): PixelProbeSample | null {
  const { width, height, pixelData, spatialData, freqData } = maps;
  if (width <= 0 || height <= 0 || !Number.isInteger(x) || !Number.isInteger(y)) {
    return null;
  }
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return null;
  }

  const idx = y * width + x;
  if (idx >= pixelData.length || idx >= spatialData.length) {
    return null;
  }

  const pixelZ = pixelData[idx];
  const spatialZ = spatialData[idx];
  const freqZ = freqData && idx < freqData.length ? freqData[idx] : null;

  return {
    x,
    y,
    pixelZ,
    spatialZ,
    freqZ,
    aboveThreshold: pixelZ >= threshold,
  };
}

/**
 * Computes the fraction of pixels in `values` with score `>= threshold` (in [0, 1]).
 */
export function computeMaskCoverage(values: Float32Array, threshold: number): number {
  const len = values.length;
  if (len === 0) {
    return 0;
  }
  let count = 0;
  for (let i = 0; i < len; i++) {
    if (values[i] >= threshold) {
      count++;
    }
  }
  return count / len;
}
