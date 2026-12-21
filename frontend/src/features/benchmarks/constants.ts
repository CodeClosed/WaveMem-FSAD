import type {
  BenchmarkSummaryRow,
  CategoryBenchmarkRow,
  DatasetKey,
  ShotCount,
  SubbandGates,
} from '../../types/api';
import { SUBBAND_ORDER } from '../../types/api';

export type BenchmarkMetricKey = 'image_auroc' | 'pixel_auroc' | 'aupro_030' | 'aupro_005';

export type PresetKey =
  | 'full_wavemem'
  | 'spatial_only'
  | 'raw_dwt'
  | 'analytical_gate'
  | 'mrfag_kcenter'
  | 'patchcore_wrn50';

export type RobustnessCorruptionKey =
  | 'clean'
  | 'gamma_dark'
  | 'vignette'
  | 'gaussian_high'
  | 'impulse_high'
  | 'mixed_lighting_noise';

export const DATASET_OPTIONS: readonly { value: DatasetKey; label: string; shortLabel: string }[] = [
  { value: 'mvtec', label: 'MVTec AD v1', shortLabel: 'MVTec v1' },
  { value: 'mvtec2', label: 'MVTec AD 2', shortLabel: 'MVTec 2' },
  { value: 'visa', label: 'VisA', shortLabel: 'VisA' },
];

export const DATASET_LABELS: Record<string, string> = {
  mvtec: 'MVTec AD v1',
  mvtec2: 'MVTec AD 2',
  visa: 'VisA',
};

export const SHOT_OPTIONS: readonly { value: ShotCount; label: string }[] = [
  { value: 1, label: 'K=1' },
  { value: 2, label: 'K=2' },
  { value: 5, label: 'K=5' },
];

export const METRIC_OPTIONS: readonly {
  value: BenchmarkMetricKey;
  label: string;
  shortLabel: string;
}[] = [
  { value: 'image_auroc', label: 'Image AUROC', shortLabel: 'Img AUROC' },
  { value: 'pixel_auroc', label: 'Pixel AUROC', shortLabel: 'Pix AUROC' },
  { value: 'aupro_030', label: 'AU-PRO@0.30', shortLabel: 'PRO@0.30' },
  { value: 'aupro_005', label: 'AU-PRO@0.05', shortLabel: 'PRO@0.05' },
];

export const METRIC_LABELS: Record<BenchmarkMetricKey, string> = {
  image_auroc: 'Image AUROC',
  pixel_auroc: 'Pixel AUROC',
  aupro_030: 'AU-PRO@0.30',
  aupro_005: 'AU-PRO@0.05',
};

export const PRESET_ORDER: readonly PresetKey[] = [
  'full_wavemem',
  'spatial_only',
  'raw_dwt',
  'analytical_gate',
  'mrfag_kcenter',
  'patchcore_wrn50',
];

export const PRESET_META: Record<PresetKey, { label: string; shortLabel: string; color: string }> = {
  full_wavemem: {
    label: 'WaveMem Full (SE-Coreset)',
    shortLabel: 'full_wavemem',
    color: '#2251a8',
  },
  spatial_only: {
    label: 'Spatial Only',
    shortLabel: 'spatial_only',
    color: '#64748b',
  },
  raw_dwt: {
    label: 'Raw DWT',
    shortLabel: 'raw_dwt',
    color: '#0f7a5a',
  },
  analytical_gate: {
    label: 'Analytical Gate',
    shortLabel: 'analytical_gate',
    color: '#a14b07',
  },
  mrfag_kcenter: {
    label: 'MR-FAG k-Center',
    shortLabel: 'mrfag_kcenter',
    color: '#6d4c9c',
  },
  patchcore_wrn50: {
    label: 'PatchCore WRN-50',
    shortLabel: 'patchcore_wrn50',
    color: '#9e5350',
  },
};

export const ROBUSTNESS_PRESETS: readonly PresetKey[] = [
  'full_wavemem',
  'spatial_only',
  'raw_dwt',
  'analytical_gate',
];

export const CORRUPTION_ORDER: readonly RobustnessCorruptionKey[] = [
  'clean',
  'gamma_dark',
  'vignette',
  'gaussian_high',
  'impulse_high',
  'mixed_lighting_noise',
];

export const CORRUPTION_LABELS: Record<RobustnessCorruptionKey, { label: string; axisLabel: string }> = {
  clean: { label: 'Clean (nominal)', axisLabel: 'Clean' },
  gamma_dark: { label: 'Gamma Dark (1.8)', axisLabel: 'Gamma\nDark' },
  vignette: { label: 'Non-uniform Vignette', axisLabel: 'Vignette' },
  gaussian_high: { label: 'Gaussian Noise (high)', axisLabel: 'Gaussian\nHigh' },
  impulse_high: { label: 'Impulse Noise (high)', axisLabel: 'Impulse\nHigh' },
  mixed_lighting_noise: { label: 'Mixed Lighting + Noise', axisLabel: 'Mixed\nL+N' },
};

export const CORESET_RATIOS: readonly number[] = [0.05, 0.1, 0.15, 0.25, 0.5, 1.0];

export const SUBBAND_COLORS: Record<keyof SubbandGates, string> = {
  LL2: '#64748b',
  LH2: '#334155',
  HL2: '#334155',
  HH2: '#334155',
  LH1: '#2251a8',
  HL1: '#2251a8',
  HH1: '#2251a8',
};

export const CHART_HEIGHT_ABLATION = 332;
export const CHART_HEIGHT_SECONDARY = 304;
export const TABLE_SKELETON_HEIGHT = 460;

export function getSummaryMetricMean(
  row: BenchmarkSummaryRow | undefined,
  metric: BenchmarkMetricKey,
): number | null {
  if (!row) return null;
  switch (metric) {
    case 'image_auroc':
      return row.image_auroc_mean;
    case 'pixel_auroc':
      return row.pixel_auroc_mean;
    case 'aupro_030':
      return row.aupro_030_mean;
    case 'aupro_005':
      return row.aupro_005_mean;
  }
}

export function getSummaryMetricStd(
  row: BenchmarkSummaryRow | undefined,
  metric: BenchmarkMetricKey,
): number | null {
  if (!row) return null;
  switch (metric) {
    case 'image_auroc':
      return row.image_auroc_std;
    case 'pixel_auroc':
      return row.pixel_auroc_std;
    case 'aupro_030':
      return row.aupro_030_std;
    case 'aupro_005':
      return row.aupro_005_std;
  }
}

export function getCategoryMetric(
  row: CategoryBenchmarkRow,
  metric: BenchmarkMetricKey,
): number | null {
  switch (metric) {
    case 'image_auroc':
      return row.image_auroc;
    case 'pixel_auroc':
      return row.pixel_auroc;
    case 'aupro_030':
      return row.aupro_030;
    case 'aupro_005':
      return row.aupro_005;
  }
}

export function formatPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '--';
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatPctPair(
  mean: number | null | undefined,
  std: number | null | undefined,
  digits = 1,
): string {
  if (mean === null || mean === undefined || !Number.isFinite(mean)) return '--';
  if (std === null || std === undefined || !Number.isFinite(std)) {
    return `${(mean * 100).toFixed(digits)}%`;
  }
  return `${(mean * 100).toFixed(digits)}% ± ${(std * 100).toFixed(digits)}%`;
}

export function formatMb(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '--';
  return `${val.toFixed(digits)} MB`;
}

export function formatFps(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '--';
  return `${val.toFixed(digits)} FPS`;
}

export function formatCategoryName(category: string): string {
  return category.replace(/_/g, ' ');
}

export function formatDatasetLabel(dataset: string): string {
  return DATASET_LABELS[dataset] ?? dataset;
}

export function extractCategoryGates(
  row: CategoryBenchmarkRow,
): { band: keyof SubbandGates; value: number }[] {
  const map: Record<keyof SubbandGates, number | null> = {
    LL2: row.gate_LL2,
    LH2: row.gate_LH2,
    HL2: row.gate_HL2,
    HH2: row.gate_HH2,
    LH1: row.gate_LH1,
    HL1: row.gate_HL1,
    HH1: row.gate_HH1,
  };
  return SUBBAND_ORDER.map((band) => {
    const raw = map[band];
    return {
      band,
      value: typeof raw === 'number' && Number.isFinite(raw) ? raw : 0,
    };
  });
}

export function getDominantBand(
  row: CategoryBenchmarkRow,
): { band: keyof SubbandGates; value: number } | null {
  const gates = extractCategoryGates(row);
  if (gates.every((g) => g.value <= 0)) return null;
  let best = gates[0];
  for (let i = 1; i < gates.length; i += 1) {
    if (gates[i].value > best.value) best = gates[i];
  }
  return best;
}

export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
