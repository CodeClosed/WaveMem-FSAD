import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AblationRow,
  CategoryBenchmarkRow,
  ParetoRow,
  RobustnessRow,
} from '../../../types/api';
import BenchmarkExplorer from '../BenchmarkExplorer';

const mockGetAblations = vi.fn<() => Promise<AblationRow[]>>();
const mockGetRobustness = vi.fn<() => Promise<RobustnessRow[]>>();
const mockGetPareto = vi.fn<() => Promise<ParetoRow[]>>();
const mockGetCategoryBenchmarks = vi.fn<() => Promise<CategoryBenchmarkRow[]>>();

vi.mock('../../../lib/api', () => ({
  getAblations: () => mockGetAblations(),
  getRobustness: () => mockGetRobustness(),
  getPareto: () => mockGetPareto(),
  getCategoryBenchmarks: () => mockGetCategoryBenchmarks(),
}));

vi.mock('../../../lib/echarts', () => ({
  EChartBox: ({
    height,
    ariaLabel,
  }: {
    option: unknown;
    height: number;
    ariaLabel?: string;
  }) => (
    <div
      data-testid="echart-box"
      data-height={String(height)}
      role="img"
      aria-label={ariaLabel}
    />
  ),
}));

function makeAblationRow(
  dataset: string,
  preset: string,
  kShots: number,
  img: number,
  pix: number,
  pro030: number,
  pro005: number,
  mem: number,
  fps: number,
  numRuns: number,
): AblationRow {
  return {
    dataset,
    preset,
    k_shots: kShots,
    corruption: 'clean',
    coreset_ratio: 0.15,
    num_runs: numRuns,
    image_auroc_mean: img,
    image_auroc_std: 0.04,
    pixel_auroc_mean: pix,
    pixel_auroc_std: 0.03,
    aupro_030_mean: pro030,
    aupro_030_std: 0.06,
    aupro_005_mean: pro005,
    aupro_005_std: 0.08,
    memory_mb_mean: mem,
    memory_mb_std: 0,
    fps_mean: fps,
    fps_std: 1.2,
  };
}

const ABLATIONS: AblationRow[] = [
  // MVTec v1 K=5
  makeAblationRow('mvtec', 'full_wavemem', 5, 0.914, 0.959, 0.879, 0.66, 1.78, 56.1, 45),
  makeAblationRow('mvtec', 'spatial_only', 5, 0.912, 0.936, 0.843, 0.632, 1.69, 112.8, 45),
  makeAblationRow('mvtec', 'raw_dwt', 5, 0.904, 0.962, 0.881, 0.657, 1.78, 56.9, 45),
  makeAblationRow('mvtec', 'analytical_gate', 5, 0.912, 0.963, 0.885, 0.664, 1.78, 56.8, 45),
  makeAblationRow('mvtec', 'mrfag_kcenter', 5, 0.908, 0.964, 0.887, 0.66, 1.78, 56.5, 45),
  makeAblationRow('mvtec', 'patchcore_wrn50', 5, 0.925, 0.96, 0.903, 0.695, 6.0, 55.0, 45),
  // MVTec v1 K=1
  makeAblationRow('mvtec', 'full_wavemem', 1, 0.864, 0.922, 0.783, 0.546, 0.36, 91.8, 45),
  makeAblationRow('mvtec', 'spatial_only', 1, 0.866, 0.896, 0.764, 0.538, 0.34, 117.8, 45),
  makeAblationRow('mvtec', 'raw_dwt', 1, 0.854, 0.891, 0.736, 0.518, 0.36, 90.8, 45),
  makeAblationRow('mvtec', 'analytical_gate', 1, 0.857, 0.892, 0.746, 0.523, 0.36, 91.1, 45),
  makeAblationRow('mvtec', 'mrfag_kcenter', 1, 0.859, 0.917, 0.771, 0.534, 0.36, 90.6, 45),
  makeAblationRow('mvtec', 'patchcore_wrn50', 1, 0.879, 0.943, 0.864, 0.628, 1.38, 77.3, 45),
  // MVTec AD 2 K=5
  makeAblationRow('mvtec2', 'full_wavemem', 5, 0.649, 0.82, 0.4, 0.147, 1.78, 57.2, 24),
  makeAblationRow('mvtec2', 'spatial_only', 5, 0.645, 0.827, 0.426, 0.155, 1.69, 114.1, 24),
  makeAblationRow('mvtec2', 'raw_dwt', 5, 0.616, 0.841, 0.447, 0.159, 1.78, 57.7, 24),
  makeAblationRow('mvtec2', 'analytical_gate', 5, 0.638, 0.841, 0.452, 0.161, 1.78, 57.5, 24),
  makeAblationRow('mvtec2', 'mrfag_kcenter', 5, 0.611, 0.824, 0.415, 0.154, 1.78, 57.0, 24),
  makeAblationRow('mvtec2', 'patchcore_wrn50', 5, 0.685, 0.853, 0.468, 0.218, 6.0, 56.1, 24),
  // VisA K=5
  makeAblationRow('visa', 'full_wavemem', 5, 0.746, 0.938, 0.73, 0.388, 1.78, 57.7, 36),
  makeAblationRow('visa', 'spatial_only', 5, 0.695, 0.835, 0.445, 0.22, 1.69, 115.3, 36),
  makeAblationRow('visa', 'raw_dwt', 5, 0.714, 0.935, 0.701, 0.345, 1.78, 58.6, 36),
  makeAblationRow('visa', 'analytical_gate', 5, 0.726, 0.945, 0.734, 0.379, 1.78, 58.3, 36),
  makeAblationRow('visa', 'mrfag_kcenter', 5, 0.717, 0.933, 0.709, 0.361, 1.78, 57.6, 36),
  makeAblationRow('visa', 'patchcore_wrn50', 5, 0.844, 0.968, 0.837, 0.578, 6.0, 57.4, 36),
];

const CORRUPTIONS = [
  'clean',
  'gamma_dark',
  'vignette',
  'gaussian_high',
  'impulse_high',
  'mixed_lighting_noise',
] as const;

const ROBUSTNESS: RobustnessRow[] = [
  ...CORRUPTIONS.map((c, i) => ({
    dataset: 'mvtec',
    preset: 'full_wavemem',
    k_shots: 5,
    corruption: c,
    coreset_ratio: 0.15,
    num_runs: 15,
    image_auroc_mean: 0.91 - i * 0.035,
    image_auroc_std: 0.05,
    pixel_auroc_mean: 0.957 - i * 0.03,
    pixel_auroc_std: 0.04,
    aupro_030_mean: 0.867 - i * 0.06,
    aupro_030_std: 0.09,
    aupro_005_mean: 0.651 - i * 0.075,
    aupro_005_std: 0.12,
    memory_mb_mean: 1.78,
    memory_mb_std: 0,
    fps_mean: 55.0,
    fps_std: 1.0,
  })),
  ...CORRUPTIONS.map((c, i) => ({
    dataset: 'mvtec',
    preset: 'analytical_gate',
    k_shots: 5,
    corruption: c,
    coreset_ratio: 0.15,
    num_runs: 15,
    image_auroc_mean: 0.905 - i * 0.063,
    image_auroc_std: 0.06,
    pixel_auroc_mean: 0.961 - i * 0.065,
    pixel_auroc_std: 0.05,
    aupro_030_mean: 0.878 - i * 0.11,
    aupro_030_std: 0.12,
    aupro_005_mean: 0.652 - i * 0.115,
    aupro_005_std: 0.14,
    memory_mb_mean: 1.78,
    memory_mb_std: 0,
    fps_mean: 55.0,
    fps_std: 1.0,
  })),
  ...CORRUPTIONS.map((c, i) => ({
    dataset: 'mvtec',
    preset: 'raw_dwt',
    k_shots: 5,
    corruption: c,
    coreset_ratio: 0.15,
    num_runs: 15,
    image_auroc_mean: 0.895 - i * 0.062,
    image_auroc_std: 0.06,
    pixel_auroc_mean: 0.961 - i * 0.07,
    pixel_auroc_std: 0.05,
    aupro_030_mean: 0.877 - i * 0.12,
    aupro_030_std: 0.12,
    aupro_005_mean: 0.651 - i * 0.116,
    aupro_005_std: 0.14,
    memory_mb_mean: 1.78,
    memory_mb_std: 0,
    fps_mean: 54.5,
    fps_std: 1.0,
  })),
  ...CORRUPTIONS.map((c, i) => ({
    dataset: 'mvtec',
    preset: 'spatial_only',
    k_shots: 5,
    corruption: c,
    coreset_ratio: 0.15,
    num_runs: 15,
    image_auroc_mean: 0.904 - i * 0.025,
    image_auroc_std: 0.05,
    pixel_auroc_mean: 0.933 - i * 0.02,
    pixel_auroc_std: 0.04,
    aupro_030_mean: 0.837 - i * 0.045,
    aupro_030_std: 0.08,
    aupro_005_mean: 0.615 - i * 0.05,
    aupro_005_std: 0.1,
    memory_mb_mean: 1.69,
    memory_mb_std: 0,
    fps_mean: 108.0,
    fps_std: 2.0,
  })),
];

const RATIOS = [0.05, 0.1, 0.15, 0.25, 0.5, 1.0] as const;

const PARETO: ParetoRow[] = [
  ...(['mvtec', 'mvtec2'] as const).flatMap((ds) =>
    (['full_wavemem', 'mrfag_kcenter'] as const).flatMap((preset) =>
      RATIOS.map((ratio, idx) => ({
        dataset: ds,
        preset,
        k_shots: 5,
        corruption: 'clean',
        coreset_ratio: ratio,
        num_runs: ds === 'mvtec' ? 15 : 8,
        image_auroc_mean: (ds === 'mvtec' ? 0.88 : 0.61) + idx * 0.008 + (preset === 'full_wavemem' ? 0.01 : 0),
        image_auroc_std: 0.04,
        pixel_auroc_mean: (ds === 'mvtec' ? 0.94 : 0.77) + idx * 0.004,
        pixel_auroc_std: 0.03,
        aupro_030_mean: (ds === 'mvtec' ? 0.82 : 0.34) + idx * 0.01,
        aupro_030_std: 0.06,
        aupro_005_mean: (ds === 'mvtec' ? 0.58 : 0.11) + idx * 0.012,
        aupro_005_std: 0.07,
        memory_mb_mean: ratio * 11.86,
        memory_mb_std: 0,
        fps_mean: 84 - idx * 12,
        fps_std: 1.1,
      })),
    ),
  ),
];

const CATEGORIES: CategoryBenchmarkRow[] = [
  {
    dataset: 'mvtec',
    category: 'bottle',
    split: 'default',
    k_shots: 5,
    seed: 0,
    corruption: 'clean',
    strategy: 'se_coreset',
    coreset_ratio: 0.15,
    gate_mode: 'learned',
    fit_seconds: 2.37,
    retained_patches: 768,
    effective_alpha: 0.376,
    image_auroc: 1.0,
    pixel_auroc: 0.984,
    aupro_030: 0.944,
    aupro_005: 0.803,
    memory_mb: 1.78,
    fps: 54.3,
    gate_LL2: 0.28,
    gate_LH2: 0.33,
    gate_HL2: 0.35,
    gate_HH2: 0.57,
    gate_LH1: 0.46,
    gate_HL1: 0.45,
    gate_HH1: 0.56,
    preset: 'full_wavemem',
    strip_url: null,
    gates_url: null,
  },
  {
    dataset: 'mvtec',
    category: 'capsule',
    split: 'default',
    k_shots: 5,
    seed: 0,
    corruption: 'clean',
    strategy: 'se_coreset',
    coreset_ratio: 0.15,
    gate_mode: 'learned',
    fit_seconds: 1.33,
    retained_patches: 768,
    effective_alpha: 0.311,
    image_auroc: 0.748,
    pixel_auroc: 0.967,
    aupro_030: 0.847,
    aupro_005: 0.535,
    memory_mb: 1.78,
    fps: 57.2,
    gate_LL2: 0.53,
    gate_LH2: 0.82,
    gate_HL2: 0.8,
    gate_HH2: 0.76,
    gate_LH1: 0.74,
    gate_HL1: 0.72,
    gate_HH1: 0.73,
    preset: 'full_wavemem',
    strip_url: null,
    gates_url: null,
  },
  {
    dataset: 'mvtec2',
    category: 'can',
    split: 'default',
    k_shots: 5,
    seed: 0,
    corruption: 'clean',
    strategy: 'se_coreset',
    coreset_ratio: 0.15,
    gate_mode: 'learned',
    fit_seconds: 1.4,
    retained_patches: 768,
    effective_alpha: 0.34,
    image_auroc: 0.622,
    pixel_auroc: 0.815,
    aupro_030: 0.412,
    aupro_005: 0.184,
    memory_mb: 1.78,
    fps: 57.9,
    gate_LL2: 0.41,
    gate_LH2: 0.48,
    gate_HL2: 0.44,
    gate_HH2: 0.51,
    gate_LH1: 0.69,
    gate_HL1: 0.58,
    gate_HH1: 0.62,
    preset: 'full_wavemem',
    strip_url: null,
    gates_url: null,
  },
  {
    dataset: 'visa',
    category: 'macaroni1',
    split: 'default',
    k_shots: 5,
    seed: 0,
    corruption: 'clean',
    strategy: 'se_coreset',
    coreset_ratio: 0.15,
    gate_mode: 'learned',
    fit_seconds: 1.38,
    retained_patches: 768,
    effective_alpha: 0.35,
    image_auroc: 0.812,
    pixel_auroc: 0.961,
    aupro_030: 0.785,
    aupro_005: 0.442,
    memory_mb: 1.78,
    fps: 58.1,
    gate_LL2: 0.39,
    gate_LH2: 0.52,
    gate_HL2: 0.49,
    gate_HH2: 0.64,
    gate_LH1: 0.59,
    gate_HL1: 0.57,
    gate_HH1: 0.77,
    preset: 'full_wavemem',
    strip_url: null,
    gates_url: null,
  },
];

describe('BenchmarkExplorer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAblations.mockResolvedValue(ABLATIONS);
    mockGetRobustness.mockResolvedValue(ROBUSTNESS);
    mockGetPareto.mockResolvedValue(PARETO);
    mockGetCategoryBenchmarks.mockResolvedValue(CATEGORIES);
  });

  it('fetches benchmark datasets concurrently and renders summary stats & charts', async () => {
    render(<BenchmarkExplorer onInspectCategory={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('91.4%');
    });

    expect(mockGetAblations).toHaveBeenCalledTimes(1);
    expect(mockGetRobustness).toHaveBeenCalledTimes(1);
    expect(mockGetPareto).toHaveBeenCalledTimes(1);
    expect(mockGetCategoryBenchmarks).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Preset Ablation Comparison')).toBeInTheDocument();
    expect(screen.getByText('Corruption Robustness Stress Test')).toBeInTheDocument();
    expect(screen.getByText('Memory vs. Accuracy Pareto Frontier')).toBeInTheDocument();
    expect(screen.getByText('Per-Category Benchmark Matrix')).toBeInTheDocument();
    expect(screen.getAllByTestId('echart-box')).toHaveLength(3);
  });

  it('updates rendered stats and headings when switching dataset, shots, and metric', async () => {
    render(<BenchmarkExplorer onInspectCategory={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('91.4%');
    });

    // Switch dataset to VisA
    const datasetGroup = screen.getByRole('tablist', { name: 'Benchmark dataset' });
    fireEvent.click(within(datasetGroup).getByRole('tab', { name: 'VisA' }));
    expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('74.6%');
    expect(screen.getByTestId('ablation-hero-badge')).toHaveTextContent('full_wavemem 74.6%');

    // Switch dataset to MVTec AD 2 (also syncs Pareto chart dataset)
    fireEvent.click(within(datasetGroup).getByRole('tab', { name: 'MVTec AD 2' }));
    expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('64.9%');
    expect(
      screen.getByRole('img', { name: /Memory Pareto frontier chart for MVTec AD 2/i }),
    ).toBeInTheDocument();

    // Switch metric to AU-PRO@0.05
    const metricGroup = screen.getByRole('tablist', { name: 'Benchmark metric' });
    fireEvent.click(within(metricGroup).getByRole('tab', { name: 'AU-PRO@0.05' }));
    expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('14.7%');
    expect(screen.getByText('WaveMem AU-PRO@0.05')).toBeInTheDocument();

    // Switch back to MVTec AD v1 and K=1
    fireEvent.click(within(datasetGroup).getByRole('tab', { name: 'MVTec AD v1' }));
    const shotsGroup = screen.getByRole('tablist', { name: 'Few-shot count' });
    fireEvent.click(within(shotsGroup).getByRole('tab', { name: 'K=1' }));
    expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('54.6%');
  });

  it('supports table search, scope filtering, sorting, and Inspect callback', async () => {
    const onInspect = vi.fn();
    render(<BenchmarkExplorer onInspectCategory={onInspect} />);

    await waitFor(() => {
      expect(screen.getByText('bottle')).toBeInTheDocument();
    });

    // Default sort: Image AUROC desc -> bottle (100.0%) first, can (62.2%) last
    let rows = within(screen.getByRole('table')).getAllByRole('row').slice(1);
    expect(rows).toHaveLength(4);
    expect(within(rows[0]).getByText('bottle')).toBeInTheDocument();
    expect(within(rows[3]).getByText('can')).toBeInTheDocument();

    // Toggle Image AUROC to asc -> can first
    const imgHeaderBtn = within(screen.getByRole('table')).getByRole('button', {
      name: /Image AUROC/i,
    });
    fireEvent.click(imgHeaderBtn);
    rows = within(screen.getByRole('table')).getAllByRole('row').slice(1);
    expect(within(rows[0]).getByText('can')).toBeInTheDocument();

    // Click Inspect -> on can row
    fireEvent.click(within(rows[0]).getByRole('button', { name: 'Inspect →' }));
    expect(onInspect).toHaveBeenCalledWith('mvtec2', 'can');

    // Search for macaroni
    const searchInput = screen.getByRole('searchbox', { name: 'Search categories' });
    fireEvent.change(searchInput, { target: { value: 'macaroni' } });
    rows = within(screen.getByRole('table')).getAllByRole('row').slice(1);
    expect(rows).toHaveLength(1);
    expect(within(rows[0]).getByText('macaroni1')).toBeInTheDocument();

    fireEvent.click(within(rows[0]).getByRole('button', { name: 'Inspect →' }));
    expect(onInspect).toHaveBeenCalledWith('visa', 'macaroni1');

    // Clear search and scope to current dataset (MVTec AD v1)
    fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
    const scopeGroup = screen.getByRole('tablist', { name: 'Category table dataset scope' });
    fireEvent.click(within(scopeGroup).getByRole('tab', { name: /MVTec AD v1 \(2\)/ }));
    rows = within(screen.getByRole('table')).getAllByRole('row').slice(1);
    expect(rows).toHaveLength(2);
  });

  it('shows inline error alert on API failure and recovers on Retry', async () => {
    mockGetAblations.mockRejectedValueOnce(new Error('Backend unavailable'));

    render(<BenchmarkExplorer onInspectCategory={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Backend unavailable');
    });

    mockGetAblations.mockResolvedValueOnce(ABLATIONS);
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

    await waitFor(() => {
      expect(screen.getByTestId('summary-wavemem-score')).toHaveTextContent('91.4%');
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });
});
