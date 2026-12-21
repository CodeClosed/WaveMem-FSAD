import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  CatalogResponse,
  DemoSamplesResponse,
  EnrollResponse,
  InspectResponse,
  SamplesResponse,
} from '../../../types/api';
import { InspectorWorkbench } from '../InspectorWorkbench';

const mockGetCatalog = vi.fn();
const mockGetSamples = vi.fn();
const mockGetDemoSamples = vi.fn();
const mockInspectV3 = vi.fn();
const mockInspectDemo = vi.fn();
const mockInspectSession = vi.fn();
const mockUploadCheckpoint = vi.fn();
const mockEnrollLiveDetector = vi.fn();

vi.mock('../../../lib/api', () => ({
  getCatalog: (...args: unknown[]) => mockGetCatalog(...args),
  getSamples: (...args: unknown[]) => mockGetSamples(...args),
  getDemoSamples: (...args: unknown[]) => mockGetDemoSamples(...args),
  inspectV3: (...args: unknown[]) => mockInspectV3(...args),
  inspectDemo: (...args: unknown[]) => mockInspectDemo(...args),
  inspectSession: (...args: unknown[]) => mockInspectSession(...args),
  uploadCheckpoint: (...args: unknown[]) => mockUploadCheckpoint(...args),
  enrollLiveDetector: (...args: unknown[]) => mockEnrollLiveDetector(...args),
}));

vi.mock('../../../lib/echarts', () => ({
  EChartBox: ({ ariaLabel, height }: { ariaLabel?: string; height: number }) => (
    <div data-testid="echart-box" aria-label={ariaLabel} style={{ height }} />
  ),
}));

vi.mock('../../canvas/LocalizationCanvas', () => ({
  LocalizationCanvas: (props: {
    queryLabel: string;
    threshold: number;
    opacity: number;
    showBinaryMask: boolean;
  }) => (
    <div
      data-testid="localization-canvas"
      data-label={props.queryLabel}
      data-threshold={String(props.threshold)}
      data-opacity={String(props.opacity)}
      data-mask={String(props.showBinaryMask)}
    >
      Canvas: {props.queryLabel}
    </div>
  ),
}));

const sampleCatalog: CatalogResponse = {
  datasets: [
    {
      key: 'mvtec',
      label: 'MVTec AD',
      categories: [
        {
          category: 'bottle',
          ckpt_filename: 'mvtec_bottle.pt',
          strip_url: '/assets/strips/bottle.png',
          gates_url: '/assets/gates/bottle.png',
          metrics: {
            image_auroc: 0.982,
            pixel_auroc: 0.964,
            aupro_030: 0.931,
            aupro_005: 0.875,
            memory_mb: 1.42,
            retained_patches: 512,
            effective_alpha: 0.42,
            fps: 42.5,
            fit_seconds: 8.3,
            subband_gates: {
              LL2: 0.05,
              LH2: 0.12,
              HL2: 0.14,
              HH2: 0.09,
              LH1: 0.24,
              HL1: 0.21,
              HH1: 0.15,
            },
          },
        },
        {
          category: 'hazelnut',
          ckpt_filename: 'mvtec_hazelnut.pt',
          strip_url: null,
          gates_url: null,
          metrics: null,
        },
      ],
    },
  ],
};

const sampleList: SamplesResponse = {
  samples: [
    {
      sample_id: 'bottle_defect_1',
      filename: 'bottle_defect.png',
      url: '/assets/samples/bottle_defect.png',
      category_hint: 'bottle',
      tag: 'DEFECT',
      label: 'Bottle crack',
    },
    {
      sample_id: 'hazelnut_defect_1',
      filename: 'hazelnut_defect.png',
      url: '/assets/samples/hazelnut_defect.png',
      category_hint: 'hazelnut',
      tag: 'DEFECT',
      label: 'Hazelnut hole',
    },
  ],
  leather_enrollment: {
    refs: [
      {
        sample_id: 'leather_ref_1',
        filename: 'ref1.png',
        url: '/assets/samples/ref1.png',
        category_hint: 'leather',
        tag: 'REF',
        label: 'Leather ref 1',
      },
    ],
    tests: [
      {
        sample_id: 'leather_test_defect',
        filename: 'test_cut.png',
        url: '/assets/samples/test_cut.png',
        category_hint: 'leather',
        tag: 'DEFECT',
        label: 'Leather cut',
      },
    ],
  },
};

const mockInspectResult: InspectResponse = {
  query_label: 'Bottle crack',
  stress_mode: 'clean',
  image_size: 224,
  image_score: 3.4,
  inference_ms: 23.6,
  memory_mb: 1.42,
  retained_patches: 512,
  effective_alpha: 0.42,
  subband_gates: {
    LL2: 0.05,
    LH2: 0.12,
    HL2: 0.14,
    HH2: 0.09,
    LH1: 0.24,
    HL1: 0.21,
    HH1: 0.15,
  },
  query_png_b64: 'AAAA',
  pixel_map: { width: 2, height: 2, min_val: 0, max_val: 3.4, data_b64: 'AAAA' },
  spatial_map: { width: 2, height: 2, min_val: 0, max_val: 2.1, data_b64: 'AAAA' },
  freq_map: { width: 2, height: 2, min_val: 0, max_val: 1.8, data_b64: 'AAAA' },
};

const mockDemoSamples: DemoSamplesResponse = {
  category: 'brushed_metal',
  image_size: 224,
  samples: [
    {
      index: 0,
      label: 'Scratch defect',
      is_defective: true,
      preview_png_b64: 'AAAA',
    },
  ],
};

const mockEnrollRes: EnrollResponse = {
  session_id: 'enroll-session-123',
  num_shots: 3,
  backbone: 'vit_small_patch14_dinov2.lvd142m',
  image_size: 224,
  fit_seconds: 12.4,
  memory_mb: 0.94,
  retained_patches: 384,
  mean_subband_gates: {
    LL2: 0.04,
    LH2: 0.11,
    HL2: 0.13,
    HH2: 0.1,
    LH1: 0.25,
    HL1: 0.2,
    HH1: 0.17,
  },
};

describe('InspectorWorkbench', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetCatalog.mockResolvedValue(sampleCatalog);
    mockGetSamples.mockResolvedValue(sampleList);
    mockGetDemoSamples.mockResolvedValue(mockDemoSamples);
    mockInspectV3.mockResolvedValue(mockInspectResult);
    mockInspectDemo.mockResolvedValue({ ...mockInspectResult, query_label: 'Scratch defect' });
    mockInspectSession.mockResolvedValue({ ...mockInspectResult, query_label: 'Leather cut' });
    mockEnrollLiveDetector.mockResolvedValue(mockEnrollRes);
  });

  it('fetches catalog and samples on mount and renders KPIs and canvas', async () => {
    render(<InspectorWorkbench />);

    await waitFor(() => {
      expect(mockGetCatalog).toHaveBeenCalledTimes(1);
      expect(mockGetSamples).toHaveBeenCalledTimes(1);
      expect(mockInspectV3).toHaveBeenCalledTimes(1);
    });

    const kpiSection = within(screen.getByLabelText('Inspection KPI summary'));
    expect(kpiSection.getByText('Anomaly Score (z)')).toBeInTheDocument();
    expect(kpiSection.getByText('3.40')).toBeInTheDocument();
    expect(kpiSection.getByTestId('inspection-verdict')).toHaveTextContent('Anomaly Detected');
    expect(kpiSection.getByTestId('verdict-delta')).toHaveTextContent('+1.40 vs threshold');
    expect(kpiSection.getByText('1.42 MB')).toBeInTheDocument();
    expect(kpiSection.getByText('23.6 ms')).toBeInTheDocument();
    expect(screen.getByTestId('localization-canvas')).toHaveAttribute('data-label', 'Bottle crack');
    expect(screen.getByTestId('echart-box')).toBeInTheDocument();
    expect(screen.getByText('v3 Benchmark Reference — bottle')).toBeInTheDocument();
  });

  it('flips verdict synchronously when threshold changes with zero extra API calls', async () => {
    render(<InspectorWorkbench />);

    await waitFor(() => {
      expect(screen.getByTestId('inspection-verdict')).toHaveTextContent('Anomaly Detected');
    });

    expect(mockInspectV3).toHaveBeenCalledTimes(1);

    const thresholdSlider = screen.getByLabelText('Decision Threshold (z)');
    fireEvent.change(thresholdSlider, { target: { value: '4.5' } });

    expect(screen.getByTestId('inspection-verdict')).toHaveTextContent('Normal');
    expect(screen.getByTestId('verdict-delta')).toHaveTextContent('-1.10 vs threshold');
    expect(screen.getByTestId('localization-canvas')).toHaveAttribute('data-threshold', '4.5');

    const opacitySlider = screen.getByLabelText('Heatmap Opacity');
    fireEvent.change(opacitySlider, { target: { value: '0.75' } });
    expect(screen.getByTestId('localization-canvas')).toHaveAttribute('data-opacity', '0.75');

    const maskCheckbox = screen.getByLabelText('Binary defect mask');
    fireEvent.click(maskCheckbox);
    expect(screen.getByTestId('localization-canvas')).toHaveAttribute('data-mask', 'true');

    expect(mockInspectV3).toHaveBeenCalledTimes(1);
    expect(mockInspectDemo).not.toHaveBeenCalled();
    expect(mockInspectSession).not.toHaveBeenCalled();
  });

  it('switches across all 4 modes and renders each mode controls', async () => {
    render(<InspectorWorkbench />);

    await waitFor(() => {
      expect(screen.getByLabelText('Dataset')).toBeInTheDocument();
    });

    // v3 controls
    expect(screen.getByLabelText('Category Checkpoint')).toBeInTheDocument();

    // Demo controls
    fireEvent.click(screen.getByRole('tab', { name: 'Demo' }));
    await waitFor(() => {
      expect(screen.getByLabelText('Synthetic Texture')).toBeInTheDocument();
    });
    expect(screen.getByLabelText('Feature Backbone')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: '1-shot' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: '2-shot' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: '5-shot' })).toBeInTheDocument();

    // Upload .pt controls
    fireEvent.click(screen.getByRole('tab', { name: 'Upload .pt' }));
    expect(screen.getByText('Drop .pt / .pth checkpoint')).toBeInTheDocument();

    // Live Enroll controls
    fireEvent.click(screen.getByRole('tab', { name: 'Live Enroll' }));
    expect(screen.getByRole('button', { name: 'Load Leather 3-Shot Preset' })).toBeInTheDocument();
    expect(
      screen.getByText(/~2–8s for mock, ~15–30s for DINOv2 on CPU/i),
    ).toBeInTheDocument();
  });

  it('renders inline error banner on failed checkpoint upload', async () => {
    mockUploadCheckpoint.mockRejectedValueOnce(new Error('Invalid checkpoint format'));

    render(<InspectorWorkbench />);

    await waitFor(() => {
      expect(mockGetCatalog).toHaveBeenCalledTimes(1);
    });

    fireEvent.click(screen.getByRole('tab', { name: 'Upload .pt' }));

    const fileInput = screen.getByTestId('checkpoint-file-input');
    const badFile = new File(['corrupt'], 'broken.pt', { type: 'application/octet-stream' });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Invalid checkpoint format');
    });

    fireEvent.click(screen.getByLabelText('Dismiss error'));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('consumes initialTarget and selects matching dataset and category', async () => {
    const onTargetConsumed = vi.fn();

    render(
      <InspectorWorkbench
        initialTarget={{ datasetKey: 'mvtec', category: 'hazelnut' }}
        onTargetConsumed={onTargetConsumed}
      />,
    );

    await waitFor(() => {
      expect(onTargetConsumed).toHaveBeenCalledTimes(1);
    });

    expect(screen.getByLabelText('Category Checkpoint')).toHaveValue('hazelnut');
    expect(mockInspectV3).toHaveBeenCalledWith(
      expect.objectContaining({
        datasetKey: 'mvtec',
        category: 'hazelnut',
        sampleId: 'hazelnut_defect_1',
      }),
      expect.any(AbortSignal),
    );
  });

  it('enrolls leather 3-shot preset and highlights leather test tray', async () => {
    render(<InspectorWorkbench />);

    await waitFor(() => {
      expect(mockGetCatalog).toHaveBeenCalledTimes(1);
    });

    fireEvent.click(screen.getByRole('tab', { name: 'Live Enroll' }));
    fireEvent.click(screen.getByRole('button', { name: 'Load Leather 3-Shot Preset' }));

    await waitFor(() => {
      expect(mockEnrollLiveDetector).toHaveBeenCalledWith(
        expect.objectContaining({ preset: 'leather' }),
      );
      expect(screen.getByTestId('leather-test-tray')).toBeInTheDocument();
    });
  });
});
