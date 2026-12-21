import { describe, expect, it } from 'vitest';
import {
  MAX_ZOOM,
  MIN_ZOOM,
  clampPan,
  clampSplitRatio,
  clampZoom,
  computeMaskCoverage,
  samplePixelProbe,
  screenToImageCoords,
  zoomAtPoint,
} from '../canvasMath';

describe('clampZoom', () => {
  it('clamps zoom to [MIN_ZOOM, MAX_ZOOM] and guards non-finite input', () => {
    expect(clampZoom(0.2)).toBe(MIN_ZOOM);
    expect(clampZoom(-3)).toBe(MIN_ZOOM);
    expect(clampZoom(3.5)).toBe(3.5);
    expect(clampZoom(20)).toBe(MAX_ZOOM);
    expect(clampZoom(Number.NaN)).toBe(MIN_ZOOM);
    expect(clampZoom(Number.POSITIVE_INFINITY)).toBe(MIN_ZOOM);
  });
});

describe('clampSplitRatio', () => {
  it('clamps split divider ratio to [0, 1]', () => {
    expect(clampSplitRatio(-0.5)).toBe(0);
    expect(clampSplitRatio(0.42)).toBeCloseTo(0.42);
    expect(clampSplitRatio(1.8)).toBe(1);
    expect(clampSplitRatio(Number.NaN)).toBe(0.5);
  });
});

describe('clampPan', () => {
  it('locks pan to (0, 0) at 1x zoom', () => {
    expect(clampPan(50, -40, 1, 400, 400)).toEqual({ panX: 0, panY: 0 });
  });

  it('clamps pan to exact half-overflow bounds at zoom > 1', () => {
    // 400x400 viewport at 2x zoom => drawn 800x800 => max pan is ±200
    expect(clampPan(350, -500, 2, 400, 400)).toEqual({ panX: 200, panY: -200 });
    expect(clampPan(-120, 75, 2, 400, 400)).toEqual({ panX: -120, panY: 75 });
  });
});

describe('zoomAtPoint', () => {
  it('anchors the image coordinate under the cursor when zooming', () => {
    const start = { zoom: 1, panX: 0, panY: 0 };
    const pointerX = 300;
    const pointerY = 100;
    const vw = 400;
    const vh = 400;
    const iw = 200;
    const ih = 200;

    const before = screenToImageCoords(pointerX, pointerY, start, vw, vh, iw, ih);
    const next = zoomAtPoint(start, 2, pointerX, pointerY, vw, vh, iw, ih);
    const after = screenToImageCoords(pointerX, pointerY, next, vw, vh, iw, ih);

    expect(next.zoom).toBe(2);
    expect(before).toEqual(after);
  });
});

describe('screenToImageCoords', () => {
  it('maps screen coordinates to integer image pixels at 1x and zoomed states', () => {
    const vw = 400;
    const vh = 400;
    const iw = 200;
    const ih = 200;

    expect(screenToImageCoords(0, 0, { zoom: 1, panX: 0, panY: 0 }, vw, vh, iw, ih)).toEqual({
      x: 0,
      y: 0,
    });
    expect(screenToImageCoords(200, 200, { zoom: 1, panX: 0, panY: 0 }, vw, vh, iw, ih)).toEqual({
      x: 100,
      y: 100,
    });
    expect(screenToImageCoords(399, 399, { zoom: 1, panX: 0, panY: 0 }, vw, vh, iw, ih)).toEqual({
      x: 199,
      y: 199,
    });

    // Out of bounds returns null
    expect(screenToImageCoords(-1, 10, { zoom: 1, panX: 0, panY: 0 }, vw, vh, iw, ih)).toBeNull();
    expect(screenToImageCoords(400, 10, { zoom: 1, panX: 0, panY: 0 }, vw, vh, iw, ih)).toBeNull();

    // At 2x zoom centered, center pixel remains (100, 100) and top-left screen hits (50, 50)
    expect(screenToImageCoords(0, 0, { zoom: 2, panX: 0, panY: 0 }, vw, vh, iw, ih)).toEqual({
      x: 50,
      y: 50,
    });
    expect(screenToImageCoords(200, 200, { zoom: 2, panX: 0, panY: 0 }, vw, vh, iw, ih)).toEqual({
      x: 100,
      y: 100,
    });
  });

  it('respects letterboxed aspect ratios cleanly', () => {
    // 400x200 viewport with 200x200 image -> image occupies x in [100, 300), y in [0, 200)
    const transform = { zoom: 1, panX: 0, panY: 0 };
    expect(screenToImageCoords(50, 100, transform, 400, 200, 200, 200)).toBeNull();
    expect(screenToImageCoords(100, 0, transform, 400, 200, 200, 200)).toEqual({ x: 0, y: 0 });
    expect(screenToImageCoords(299, 199, transform, 400, 200, 200, 200)).toEqual({ x: 199, y: 199 });
  });
});

describe('samplePixelProbe', () => {
  const maps = {
    width: 2,
    height: 2,
    pixelData: new Float32Array([0.1, 0.7, 0.5, 0.9]),
    spatialData: new Float32Array([0.2, 0.6, 0.4, 0.8]),
    freqData: new Float32Array([0.05, 0.85, 0.3, 0.95]),
  };

  it('returns exact z-scores and threshold verdict for valid coordinates', () => {
    expect(samplePixelProbe(0, 0, maps, 0.5)).toEqual({
      x: 0,
      y: 0,
      pixelZ: maps.pixelData[0],
      spatialZ: maps.spatialData[0],
      freqZ: maps.freqData[0],
      aboveThreshold: false,
    });

    expect(samplePixelProbe(0, 1, maps, 0.5)).toEqual({
      x: 0,
      y: 1,
      pixelZ: maps.pixelData[2],
      spatialZ: maps.spatialData[2],
      freqZ: maps.freqData[2],
      aboveThreshold: true,
    });
  });

  it('returns null freqZ when MR-FAG gate map is null', () => {
    const sample = samplePixelProbe(
      1,
      1,
      { ...maps, freqData: null },
      0.5,
    );
    expect(sample?.freqZ).toBeNull();
    expect(sample?.aboveThreshold).toBe(true);
  });

  it('returns null for out-of-bounds or non-integer coordinates', () => {
    expect(samplePixelProbe(-1, 0, maps, 0.5)).toBeNull();
    expect(samplePixelProbe(2, 0, maps, 0.5)).toBeNull();
    expect(samplePixelProbe(0.5, 0, maps, 0.5)).toBeNull();
  });
});

describe('computeMaskCoverage', () => {
  it('computes exact fraction of pixels >= threshold', () => {
    expect(computeMaskCoverage(new Float32Array([]), 0.5)).toBe(0);
    expect(computeMaskCoverage(new Float32Array([0.1, 0.49, 0.5, 0.9]), 0.5)).toBeCloseTo(0.5, 6);
    expect(computeMaskCoverage(new Float32Array([0.1, 0.2]), 0.8)).toBe(0);
    expect(computeMaskCoverage(new Float32Array([0.9, 1.0]), 0.8)).toBe(1);
  });
});
