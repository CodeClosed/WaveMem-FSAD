import { describe, expect, it } from 'vitest';
import {
  INFERNO_LUT,
  decodeFloat32Map,
  normalizeMapValue,
  renderFusedOverlayToImageData,
  renderHeatmapToImageData,
} from '../colormap';

function encodeFloat32LittleEndianBase64(values: number[]): string {
  const buffer = new ArrayBuffer(values.length * 4);
  const view = new DataView(buffer);
  for (let i = 0; i < values.length; i++) {
    view.setFloat32(i * 4, values[i], true);
  }
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function relativeLuminance(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

describe('INFERNO_LUT', () => {
  it('has 256 RGB entries within [0, 255]', () => {
    expect(INFERNO_LUT).toBeInstanceOf(Uint8Array);
    expect(INFERNO_LUT.length).toBe(256 * 3);
    for (let i = 0; i < INFERNO_LUT.length; i++) {
      expect(INFERNO_LUT[i]).toBeGreaterThanOrEqual(0);
      expect(INFERNO_LUT[i]).toBeLessThanOrEqual(255);
    }
  });

  it('matches matplotlib inferno endpoints and increases perceptually in luminance', () => {
    // Low end near dark violet-black (0, 0, 4)
    expect(INFERNO_LUT[0]).toBeLessThanOrEqual(2);
    expect(INFERNO_LUT[1]).toBeLessThanOrEqual(2);
    expect(INFERNO_LUT[2]).toBeGreaterThanOrEqual(2);
    expect(INFERNO_LUT[2]).toBeLessThanOrEqual(6);

    // High end bright yellow (252, 255, 164)
    const end = 255 * 3;
    expect(INFERNO_LUT[end]).toBeGreaterThanOrEqual(248);
    expect(INFERNO_LUT[end + 1]).toBeGreaterThanOrEqual(250);
    expect(INFERNO_LUT[end + 2]).toBeGreaterThanOrEqual(160);
    expect(INFERNO_LUT[end + 2]).toBeLessThanOrEqual(170);

    // Sampled luminance increases monotonically across stops
    let prevLum = -1;
    for (let idx = 0; idx <= 255; idx += 17) {
      const base = idx * 3;
      const lum = relativeLuminance(INFERNO_LUT[base], INFERNO_LUT[base + 1], INFERNO_LUT[base + 2]);
      expect(lum).toBeGreaterThan(prevLum);
      prevLum = lum;
    }
  });
});

describe('decodeFloat32Map', () => {
  it('round-trips little-endian float32 values accurately', () => {
    const expected = [0, -1.25, 0.5, 3.1415927, 42.75, 1e-4];
    const b64 = encodeFloat32LittleEndianBase64(expected);
    const decoded = decodeFloat32Map({
      width: 3,
      height: 2,
      min_val: -1.25,
      max_val: 42.75,
      data_b64: b64,
    });

    expect(decoded).toBeInstanceOf(Float32Array);
    expect(decoded.length).toBe(6);
    for (let i = 0; i < expected.length; i++) {
      expect(decoded[i]).toBeCloseTo(expected[i], 5);
    }
  });

  it('decodes explicit little-endian bytes for 1.0f (00 00 80 3F)', () => {
    const leOneBytes = new Uint8Array([0x00, 0x00, 0x80, 0x3f]);
    const b64 = btoa(String.fromCharCode(...leOneBytes));
    const decoded = decodeFloat32Map({
      width: 1,
      height: 1,
      min_val: 1,
      max_val: 1,
      data_b64: b64,
    });
    expect(decoded[0]).toBe(1);
  });

  it('throws on byte length mismatch', () => {
    const b64 = encodeFloat32LittleEndianBase64([1, 2]);
    expect(() =>
      decodeFloat32Map({
        width: 2,
        height: 2,
        min_val: 1,
        max_val: 2,
        data_b64: b64,
      }),
    ).toThrow(/mismatch/i);
  });
});

describe('normalizeMapValue', () => {
  it('returns 0 when span is zero or smaller than 1e-8', () => {
    expect(normalizeMapValue(5, 5, 5)).toBe(0);
    expect(normalizeMapValue(1, 1, 1 + 1e-9)).toBe(0);
  });

  it('normalizes linearly and clamps to [0, 1]', () => {
    expect(normalizeMapValue(2, 0, 10)).toBeCloseTo(0.2, 6);
    expect(normalizeMapValue(-5, 0, 10)).toBe(0);
    expect(normalizeMapValue(15, 0, 10)).toBe(1);
    expect(normalizeMapValue(Number.NaN, 0, 10)).toBe(0);
  });
});

describe('renderHeatmapToImageData', () => {
  it('maps min/max to inferno endpoints and reuses target buffer when dimensions match', () => {
    const values = new Float32Array([0, 1]);
    const first = renderHeatmapToImageData(values, 2, 1, 0, 1);

    expect(first.data[0]).toBe(INFERNO_LUT[0]);
    expect(first.data[1]).toBe(INFERNO_LUT[1]);
    expect(first.data[2]).toBe(INFERNO_LUT[2]);
    expect(first.data[3]).toBe(255);

    const end = 255 * 3;
    expect(first.data[4]).toBe(INFERNO_LUT[end]);
    expect(first.data[5]).toBe(INFERNO_LUT[end + 1]);
    expect(first.data[6]).toBe(INFERNO_LUT[end + 2]);
    expect(first.data[7]).toBe(255);

    const second = renderHeatmapToImageData(new Float32Array([1, 0]), 2, 1, 0, 1, first);
    expect(second).toBe(first);
    expect(second.data[0]).toBe(INFERNO_LUT[end]);

    const resized = renderHeatmapToImageData(new Float32Array([0, 0, 0, 1]), 2, 2, 0, 1, first);
    expect(resized).not.toBe(first);
    expect(resized.width).toBe(2);
    expect(resized.height).toBe(2);
  });
});

describe('renderFusedOverlayToImageData', () => {
  it('alpha blends overlay, reuses target buffer, and highlights binary mask with contour outline', () => {
    // 3x3 grid with center pixel (1,1) and right neighbor (2,1) above threshold
    const width = 3;
    const height = 3;
    const queryRgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < width * height; i++) {
      queryRgba[i * 4] = 100;
      queryRgba[i * 4 + 1] = 100;
      queryRgba[i * 4 + 2] = 100;
      queryRgba[i * 4 + 3] = 255;
    }

    const values = new Float32Array([
      0.1, 0.1, 0.1,
      0.1, 0.9, 0.9,
      0.1, 0.1, 0.1,
    ]);

    const noMask = renderFusedOverlayToImageData(
      queryRgba,
      values,
      width,
      height,
      0,
      1,
      0.5,
      0.5,
      false,
    );

    // At opacity 0, result equals query pixel exactly
    const zeroOpacity = renderFusedOverlayToImageData(
      queryRgba,
      values,
      width,
      height,
      0,
      1,
      0,
      0.5,
      false,
    );
    expect(zeroOpacity.data[0]).toBe(100);
    expect(zeroOpacity.data[1]).toBe(100);
    expect(zeroOpacity.data[2]).toBe(100);

    // Reuse buffer when toggling showBinaryMask on
    const withMask = renderFusedOverlayToImageData(
      queryRgba,
      values,
      width,
      height,
      0,
      1,
      0.5,
      0.5,
      true,
      noMask,
    );
    expect(withMask).toBe(noMask);

    // Corner pixel (0,0) is below threshold and matches unmasked blend
    const cornerIdx = 0;
    const expectedCornerR = Math.round(0.5 * 100 + 0.5 * INFERNO_LUT[Math.round(0.1 * 255) * 3]);
    expect(withMask.data[cornerIdx]).toBe(expectedCornerR);

    // Center pixel (1,1) is >= threshold and borders below-threshold neighbors -> crisp white contour
    const centerIdx = (1 * width + 1) * 4;
    expect(withMask.data[centerIdx]).toBe(255);
    expect(withMask.data[centerIdx + 1]).toBe(255);
    expect(withMask.data[centerIdx + 2]).toBe(255);
    expect(withMask.data[centerIdx + 3]).toBe(255);
  });

  it('applies anomaly crimson wash to interior masked pixels', () => {
    // 3x3 all above threshold -> center (1,1) is strictly interior
    const width = 3;
    const height = 3;
    const queryRgba = new Uint8ClampedArray(width * height * 4).fill(50);
    const values = new Float32Array(width * height).fill(0.9);

    const out = renderFusedOverlayToImageData(
      queryRgba,
      values,
      width,
      height,
      0,
      1,
      0.5,
      0.5,
      true,
    );

    const center = (1 * width + 1) * 4;
    expect(out.data[center]).toBeGreaterThan(out.data[center + 1]);
    expect(out.data[center]).toBeGreaterThan(out.data[center + 2]);
  });
});
