import type { Float32MapPayload } from '../types/api';

/**
 * 17 evenly spaced RGB control points sampled from Matplotlib's `inferno` colormap (0..1).
 * Interpolated once at module load into a 256-entry Uint8Array LUT (RGB triplets).
 */
const INFERNO_STOPS: ReadonlyArray<readonly [number, number, number]> = [
  [0.001462, 0.000466, 0.013866],
  [0.042253, 0.028139, 0.141141],
  [0.129285, 0.047293, 0.290788],
  [0.238273, 0.036621, 0.396353],
  [0.3415, 0.062325, 0.429425],
  [0.441207, 0.099338, 0.431594],
  [0.54092, 0.134729, 0.415123],
  [0.640135, 0.171438, 0.381065],
  [0.735683, 0.215906, 0.330245],
  [0.822386, 0.275197, 0.266085],
  [0.894305, 0.353399, 0.193584],
  [0.946965, 0.449191, 0.115272],
  [0.978422, 0.557937, 0.034931],
  [0.987874, 0.675267, 0.065257],
  [0.974638, 0.797692, 0.206332],
  [0.947594, 0.917399, 0.410665],
  [0.988362, 0.998364, 0.644924],
];

function buildInfernoLut(): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  const maxStopIndex = INFERNO_STOPS.length - 1;

  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * maxStopIndex;
    const lo = Math.floor(pos);
    const hi = Math.min(maxStopIndex, lo + 1);
    const t = pos - lo;

    const c0 = INFERNO_STOPS[lo];
    const c1 = INFERNO_STOPS[hi];

    const r = c0[0] + (c1[0] - c0[0]) * t;
    const g = c0[1] + (c1[1] - c0[1]) * t;
    const b = c0[2] + (c1[2] - c0[2]) * t;

    const base = i * 3;
    lut[base] = Math.min(255, Math.max(0, Math.round(r * 255)));
    lut[base + 1] = Math.min(255, Math.max(0, Math.round(g * 255)));
    lut[base + 2] = Math.min(255, Math.max(0, Math.round(b * 255)));
  }

  return lut;
}

export const INFERNO_LUT: Uint8Array = buildInfernoLut();

function allocateImageData(width: number, height: number, target?: ImageData): ImageData {
  if (target && target.width === width && target.height === height) {
    return target;
  }
  if (typeof ImageData === 'function') {
    return new ImageData(width, height);
  }
  return {
    data: new Uint8ClampedArray(width * height * 4),
    width,
    height,
    colorSpace: 'srgb',
  } as ImageData;
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const clean = b64.includes(',') ? b64.slice(b64.indexOf(',') + 1) : b64;
  const binary = atob(clean.replace(/\s+/g, ''));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

/**
 * Decodes a base64-encoded little-endian Float32 anomaly map payload into a Float32Array.
 * Uses DataView for guaranteed endian safety across CPU architectures.
 */
export function decodeFloat32Map(payload: Float32MapPayload): Float32Array {
  const { width, height, data_b64: dataB64 } = payload;
  if (width <= 0 || height <= 0) {
    return new Float32Array(0);
  }

  const pixelCount = width * height;
  const expectedBytes = pixelCount * 4;
  const bytes = decodeBase64ToBytes(dataB64);

  if (bytes.byteLength !== expectedBytes) {
    throw new Error(
      `Float32 map byte length mismatch: expected ${expectedBytes} bytes for ${width}x${height}, got ${bytes.byteLength}`,
    );
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

/**
 * Matches `src/wavemem/visualization.py::normalize_map`.
 * Returns 0 when span < 1e-8 or input is non-finite; otherwise clamps normalized output to [0, 1].
 */
export function normalizeMapValue(val: number, minVal: number, maxVal: number): number {
  if (!Number.isFinite(val) || !Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return 0;
  }
  const span = maxVal - minVal;
  if (span < 1e-8) {
    return 0;
  }
  const norm = (val - minVal) / span;
  if (norm <= 0) return 0;
  if (norm >= 1) return 1;
  return norm;
}

/**
 * Renders a scalar anomaly map using the Matplotlib `inferno` LUT into an ImageData buffer.
 * Reuses `target` when its width and height match.
 */
export function renderHeatmapToImageData(
  values: Float32Array,
  width: number,
  height: number,
  minVal: number,
  maxVal: number,
  target?: ImageData,
): ImageData {
  const imageData = allocateImageData(width, height, target);
  const out = imageData.data;
  const count = width * height;
  const span = maxVal - minVal;
  const validSpan = Number.isFinite(minVal) && Number.isFinite(maxVal) && span >= 1e-8;
  const invSpan = validSpan ? 255 / span : 0;

  for (let i = 0; i < count; i++) {
    const v = values[i];
    let lutPos = 0;
    if (validSpan && Number.isFinite(v)) {
      const scaled = (v - minVal) * invSpan;
      lutPos = scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.round(scaled);
    }
    const lutBase = lutPos * 3;
    const dst = i * 4;
    out[dst] = INFERNO_LUT[lutBase];
    out[dst + 1] = INFERNO_LUT[lutBase + 1];
    out[dst + 2] = INFERNO_LUT[lutBase + 2];
    out[dst + 3] = 255;
  }

  return imageData;
}

/**
 * Alpha-blends the `inferno` anomaly heatmap over RGB query pixels matching
 * `src/wavemem/visualization.py::overlay_heatmap`: (1 - alpha) * rgb + alpha * heat.
 * When `showBinaryMask` is true, highlights `z >= threshold` pixels with a crimson
 * anomaly wash and a crisp 1px high-contrast white contour outline along mask edges.
 * Reuses `target` when dimensions match.
 */
export function renderFusedOverlayToImageData(
  queryRgba: Uint8ClampedArray,
  values: Float32Array,
  width: number,
  height: number,
  minVal: number,
  maxVal: number,
  opacity: number,
  threshold: number,
  showBinaryMask: boolean,
  target?: ImageData,
): ImageData {
  const imageData = allocateImageData(width, height, target);
  const out = imageData.data;
  const count = width * height;
  const alpha = Math.min(1, Math.max(0, Number.isFinite(opacity) ? opacity : 0.5));
  const invAlpha = 1 - alpha;
  const span = maxVal - minVal;
  const validSpan = Number.isFinite(minVal) && Number.isFinite(maxVal) && span >= 1e-8;
  const invSpan = validSpan ? 255 / span : 0;

  for (let i = 0; i < count; i++) {
    const v = values[i];
    let lutPos = 0;
    if (validSpan && Number.isFinite(v)) {
      const scaled = (v - minVal) * invSpan;
      lutPos = scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.round(scaled);
    }
    const lutBase = lutPos * 3;
    const dst = i * 4;

    const qr = queryRgba[dst];
    const qg = queryRgba[dst + 1];
    const qb = queryRgba[dst + 2];

    let r = invAlpha * qr + alpha * INFERNO_LUT[lutBase];
    let g = invAlpha * qg + alpha * INFERNO_LUT[lutBase + 1];
    let b = invAlpha * qb + alpha * INFERNO_LUT[lutBase + 2];

    if (showBinaryMask && v >= threshold) {
      const x = i % width;
      const y = (i - x) / width;
      const isEdge =
        (x > 0 && values[i - 1] < threshold) ||
        (x < width - 1 && values[i + 1] < threshold) ||
        (y > 0 && values[i - width] < threshold) ||
        (y < height - 1 && values[i + width] < threshold);

      if (isEdge) {
        // High-contrast crisp contour border readable over both dark and bright regions.
        r = 255;
        g = 255;
        b = 255;
      } else {
        // High-contrast anomaly crimson tint (#c4322b -> 196, 50, 43) preserving underlying texture.
        r = r * 0.42 + 224 * 0.58;
        g = g * 0.42 + 44 * 0.58;
        b = b * 0.42 + 38 * 0.58;
      }
    }

    out[dst] = r <= 0 ? 0 : r >= 255 ? 255 : Math.round(r);
    out[dst + 1] = g <= 0 ? 0 : g >= 255 ? 255 : Math.round(g);
    out[dst + 2] = b <= 0 ? 0 : b >= 255 ? 255 : Math.round(b);
    out[dst + 3] = 255;
  }

  return imageData;
}

/**
 * Generates CSS linear-gradient stops matching `INFERNO_LUT` for legend bars.
 */
export function buildInfernoCssGradient(): string {
  const sampleCount = 10;
  const stops: string[] = [];
  for (let i = 0; i <= sampleCount; i++) {
    const idx = Math.round((i / sampleCount) * 255);
    const base = idx * 3;
    const pct = Math.round((i / sampleCount) * 100);
    stops.push(`rgb(${INFERNO_LUT[base]}, ${INFERNO_LUT[base + 1]}, ${INFERNO_LUT[base + 2]}) ${pct}%`);
  }
  return `linear-gradient(to right, ${stops.join(', ')})`;
}
