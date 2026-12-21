export type StressMode =
  | 'clean'
  | 'gamma_dark'
  | 'gamma_bright'
  | 'vignette'
  | 'gaussian_low'
  | 'gaussian_high'
  | 'impulse_low'
  | 'impulse_high'
  | 'mixed_lighting_noise';

export type DatasetKey = 'mvtec' | 'mvtec2' | 'visa';
export type SampleTag = 'GOOD' | 'DEFECT' | 'REF';
export type DemoCategory = 'brushed_metal' | 'woven_grid';
export type ShotCount = 1 | 2 | 5;

export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  v3_checkpoint_count: number;
}

export interface SubbandGates {
  LL2: number;
  LH2: number;
  HL2: number;
  HH2: number;
  LH1: number;
  HL1: number;
  HH1: number;
}

export interface CategoryMetrics {
  image_auroc: number;
  pixel_auroc: number;
  aupro_030: number;
  aupro_005: number;
  memory_mb: number;
  retained_patches: number;
  effective_alpha: number;
  fps: number;
  fit_seconds: number;
  subband_gates: SubbandGates;
}

export interface CategoryEntry {
  category: string;
  ckpt_filename: string;
  strip_url: string | null;
  gates_url: string | null;
  metrics: CategoryMetrics | null;
}

export interface DatasetCatalog {
  key: string;
  label: string;
  categories: CategoryEntry[];
}

export interface CatalogResponse {
  datasets: DatasetCatalog[];
}

export interface BundledSample {
  sample_id: string;
  filename: string;
  url: string;
  category_hint: string | null;
  tag: SampleTag;
  label: string;
}

export interface LeatherEnrollmentSamples {
  refs: BundledSample[];
  tests: BundledSample[];
}

export interface SamplesResponse {
  samples: BundledSample[];
  leather_enrollment: LeatherEnrollmentSamples;
}

export interface DemoSampleItem {
  index: number;
  label: string;
  is_defective: boolean;
  preview_png_b64: string;
}

export interface DemoSamplesResponse {
  category: string;
  image_size: number;
  samples: DemoSampleItem[];
}

export interface Float32MapPayload {
  width: number;
  height: number;
  min_val: number;
  max_val: number;
  data_b64: string;
}

export interface InspectDemoRequest {
  category: DemoCategory;
  backbone: string;
  k_shots: ShotCount;
  sample_index: number;
  stress_mode: StressMode;
}

export interface InspectResponse {
  query_label: string;
  stress_mode: StressMode;
  image_size: number;
  image_score: number;
  inference_ms: number;
  memory_mb: number;
  retained_patches: number;
  effective_alpha: number;
  subband_gates: Record<string, number>;
  query_png_b64: string;
  pixel_map: Float32MapPayload;
  spatial_map: Float32MapPayload;
  freq_map: Float32MapPayload | null;
}

export interface CheckpointUploadResponse {
  session_id: string;
  filename: string;
  image_size: number;
  backbone_name: string;
  memory_mb: number;
  retained_patches: number;
  has_gate: boolean;
}

export interface EnrollResponse {
  session_id: string;
  num_shots: number;
  backbone: string;
  image_size: number;
  fit_seconds: number;
  memory_mb: number;
  retained_patches: number;
  mean_subband_gates: Record<string, number>;
}

export interface BenchmarkSummaryRow {
  dataset: string;
  preset: string;
  k_shots: number;
  corruption: string;
  coreset_ratio: number;
  num_runs: number;
  image_auroc_mean: number | null;
  image_auroc_std: number | null;
  pixel_auroc_mean: number | null;
  pixel_auroc_std: number | null;
  aupro_030_mean: number | null;
  aupro_030_std: number | null;
  aupro_005_mean: number | null;
  aupro_005_std: number | null;
  memory_mb_mean: number | null;
  memory_mb_std: number | null;
  fps_mean: number | null;
  fps_std: number | null;
}

export type AblationRow = BenchmarkSummaryRow;
export type RobustnessRow = BenchmarkSummaryRow;
export type ParetoRow = BenchmarkSummaryRow;

export interface CategoryBenchmarkRow {
  dataset: string;
  category: string;
  split: string;
  k_shots: number;
  seed: number;
  corruption: string;
  strategy: string;
  coreset_ratio: number;
  gate_mode: string;
  fit_seconds: number | null;
  retained_patches: number;
  effective_alpha: number | null;
  image_auroc: number | null;
  pixel_auroc: number | null;
  aupro_030: number | null;
  aupro_005: number | null;
  memory_mb: number | null;
  fps: number | null;
  gate_LL2: number | null;
  gate_LH2: number | null;
  gate_HL2: number | null;
  gate_HH2: number | null;
  gate_LH1: number | null;
  gate_HL1: number | null;
  gate_HH1: number | null;
  preset: string;
  strip_url: string | null;
  gates_url: string | null;
}

export interface LocalizationCanvasProps {
  queryPngB64: string;
  pixelMap: Float32MapPayload;
  spatialMap: Float32MapPayload;
  freqMap: Float32MapPayload | null;
  threshold: number;
  opacity: number;
  showBinaryMask: boolean;
  queryLabel: string;
  stressMode: StressMode;
}

export interface InspectorTarget {
  datasetKey: string;
  category: string;
}

export const STRESS_MODES: readonly { value: StressMode; label: string; group: string }[] = [
  { value: 'clean', label: 'Clean (none)', group: 'Nominal' },
  { value: 'gamma_dark', label: 'Gamma dark (1.8)', group: 'Lighting' },
  { value: 'gamma_bright', label: 'Gamma bright (0.55)', group: 'Lighting' },
  { value: 'vignette', label: 'Non-uniform vignette', group: 'Lighting' },
  { value: 'gaussian_low', label: 'Gaussian noise (low)', group: 'Sensor' },
  { value: 'gaussian_high', label: 'Gaussian noise (high)', group: 'Sensor' },
  { value: 'impulse_low', label: 'Impulse noise (low)', group: 'Sensor' },
  { value: 'impulse_high', label: 'Impulse noise (high)', group: 'Sensor' },
  { value: 'mixed_lighting_noise', label: 'Mixed lighting + noise', group: 'Combined' },
];

export const SUBBAND_ORDER: readonly (keyof SubbandGates)[] = [
  'LL2',
  'LH2',
  'HL2',
  'HH2',
  'LH1',
  'HL1',
  'HH1',
];
