import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react';
import {
  decodeFloat32Map,
  renderFusedOverlayToImageData,
  renderHeatmapToImageData,
} from '../../lib/colormap';
import type { Float32MapPayload } from '../../types/api';
import { computeMaskCoverage, type ProbeMaps } from './canvasMath';

export interface CanvasSurfaces {
  queryCanvas: HTMLCanvasElement | null;
  spatialCanvas: HTMLCanvasElement | null;
  freqCanvas: HTMLCanvasElement | null;
  fusedCanvas: HTMLCanvasElement | null;
}

export interface DecodedInspectionAssets {
  width: number;
  height: number;
  surfacesRef: MutableRefObject<CanvasSurfaces>;
  subscribeRepaint: (listener: () => void) => () => void;
  maps: ProbeMaps | null;
  maskCoverage: number;
  error: string | null;
}

interface UseDecodedInspectionAssetsInput {
  queryPngB64: string;
  pixelMap: Float32MapPayload;
  spatialMap: Float32MapPayload;
  freqMap: Float32MapPayload | null;
  threshold: number;
  opacity: number;
  showBinaryMask: boolean;
}

function ensureCanvas(
  existing: HTMLCanvasElement | null,
  width: number,
  height: number,
): HTMLCanvasElement {
  const canvas = existing ?? document.createElement('canvas');
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return canvas;
}

export function useDecodedInspectionAssets({
  queryPngB64,
  pixelMap,
  spatialMap,
  freqMap,
  threshold,
  opacity,
  showBinaryMask,
}: UseDecodedInspectionAssetsInput): DecodedInspectionAssets {
  const width = pixelMap.width;
  const height = pixelMap.height;

  const decoded = useMemo(() => {
    try {
      const pixelData = decodeFloat32Map(pixelMap);
      const spatialData = decodeFloat32Map(spatialMap);
      const freqData = freqMap ? decodeFloat32Map(freqMap) : null;
      return {
        maps: {
          width,
          height,
          pixelData,
          spatialData,
          freqData,
        } satisfies ProbeMaps,
        error: null as string | null,
      };
    } catch (err) {
      return {
        maps: null,
        error: err instanceof Error ? err.message : 'Failed to decode anomaly map payloads.',
      };
    }
  }, [pixelMap, spatialMap, freqMap, width, height]);

  const surfacesRef = useRef<CanvasSurfaces>({
    queryCanvas: null,
    spatialCanvas: null,
    freqCanvas: null,
    fusedCanvas: null,
  });
  const queryRgbaRef = useRef<Uint8ClampedArray | null>(null);

  const spatialImageDataRef = useRef<ImageData | undefined>(undefined);
  const freqImageDataRef = useRef<ImageData | undefined>(undefined);
  const fusedImageDataRef = useRef<ImageData | undefined>(undefined);

  const [queryReadyToken, setQueryReadyToken] = useState(0);
  const [queryError, setQueryError] = useState<string | null>(null);
  const repaintListenersRef = useRef<Set<() => void>>(new Set());

  const subscribeRepaint = useCallback((listener: () => void) => {
    repaintListenersRef.current.add(listener);
    return () => {
      repaintListenersRef.current.delete(listener);
    };
  }, []);

  const notifyRepaint = useCallback(() => {
    for (const listener of repaintListenersRef.current) {
      listener();
    }
  }, []);

  // Decode query PNG once per queryPngB64/dimension change and extract raw RGBA buffer.
  useEffect(() => {
    let cancelled = false;

    if (!queryPngB64 || width <= 0 || height <= 0) {
      queryRgbaRef.current = null;
      surfacesRef.current.queryCanvas = null;
      return;
    }

    const img = new Image();
    img.decoding = 'async';
    const src = queryPngB64.startsWith('data:')
      ? queryPngB64
      : `data:image/png;base64,${queryPngB64}`;

    const handleLoad = () => {
      if (cancelled) return;
      const canvas = ensureCanvas(surfacesRef.current.queryCanvas, width, height);
      surfacesRef.current.queryCanvas = canvas;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        setQueryError('Could not acquire 2D canvas context for query decoding.');
        return;
      }
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);
      try {
        const imgData = ctx.getImageData(0, 0, width, height);
        queryRgbaRef.current = imgData.data;
        setQueryError(null);
        setQueryReadyToken((t) => t + 1);
      } catch (err) {
        setQueryError(err instanceof Error ? err.message : 'Failed to extract query pixels.');
      }
    };

    const handleError = () => {
      if (cancelled) return;
      queryRgbaRef.current = null;
      setQueryError('Failed to decode query PNG image.');
    };

    img.addEventListener('load', handleLoad);
    img.addEventListener('error', handleError);
    img.src = src;

    return () => {
      cancelled = true;
      img.removeEventListener('load', handleLoad);
      img.removeEventListener('error', handleError);
      img.src = '';
    };
  }, [queryPngB64, width, height]);

  // Render spatial and optional MR-FAG frequency heatmaps whenever decoded map payloads change.
  useEffect(() => {
    const maps = decoded.maps;
    if (!maps || width <= 0 || height <= 0) return;

    const spatialCanvas = ensureCanvas(
      surfacesRef.current.spatialCanvas,
      spatialMap.width,
      spatialMap.height,
    );
    surfacesRef.current.spatialCanvas = spatialCanvas;
    const sCtx = spatialCanvas.getContext('2d');
    if (sCtx) {
      spatialImageDataRef.current = renderHeatmapToImageData(
        maps.spatialData,
        spatialMap.width,
        spatialMap.height,
        spatialMap.min_val,
        spatialMap.max_val,
        spatialImageDataRef.current,
      );
      sCtx.putImageData(spatialImageDataRef.current, 0, 0);
    }

    if (freqMap && maps.freqData) {
      const freqCanvas = ensureCanvas(
        surfacesRef.current.freqCanvas,
        freqMap.width,
        freqMap.height,
      );
      surfacesRef.current.freqCanvas = freqCanvas;
      const fCtx = freqCanvas.getContext('2d');
      if (fCtx) {
        freqImageDataRef.current = renderHeatmapToImageData(
          maps.freqData,
          freqMap.width,
          freqMap.height,
          freqMap.min_val,
          freqMap.max_val,
          freqImageDataRef.current,
        );
        fCtx.putImageData(freqImageDataRef.current, 0, 0);
      }
    } else {
      surfacesRef.current.freqCanvas = null;
      freqImageDataRef.current = undefined;
    }

    notifyRepaint();
  }, [decoded.maps, spatialMap, freqMap, width, height, notifyRepaint]);

  // Render fused overlay + optional binary mask contour reusing ImageData buffer.
  useEffect(() => {
    const maps = decoded.maps;
    const queryRgba = queryRgbaRef.current;
    if (!maps || !queryRgba || width <= 0 || height <= 0) return;
    if (queryRgba.length !== width * height * 4) return;

    const fusedCanvas = ensureCanvas(surfacesRef.current.fusedCanvas, width, height);
    surfacesRef.current.fusedCanvas = fusedCanvas;
    const ctx = fusedCanvas.getContext('2d');
    if (!ctx) return;

    fusedImageDataRef.current = renderFusedOverlayToImageData(
      queryRgba,
      maps.pixelData,
      width,
      height,
      pixelMap.min_val,
      pixelMap.max_val,
      opacity,
      threshold,
      showBinaryMask,
      fusedImageDataRef.current,
    );
    ctx.putImageData(fusedImageDataRef.current, 0, 0);

    notifyRepaint();
  }, [decoded.maps, pixelMap, queryReadyToken, opacity, threshold, showBinaryMask, width, height, notifyRepaint]);

  const maskCoverage = useMemo(() => {
    if (!decoded.maps) return 0;
    return computeMaskCoverage(decoded.maps.pixelData, threshold);
  }, [decoded.maps, threshold]);

  return {
    width,
    height,
    surfacesRef,
    subscribeRepaint,
    maps: decoded.maps,
    maskCoverage,
    error: decoded.error ?? queryError,
  };
}
