import type {
  AblationRow,
  CatalogResponse,
  CategoryBenchmarkRow,
  CheckpointUploadResponse,
  DemoCategory,
  DemoSamplesResponse,
  EnrollResponse,
  HealthResponse,
  InspectDemoRequest,
  InspectResponse,
  ParetoRow,
  RobustnessRow,
  SamplesResponse,
  StressMode,
} from '../types/api';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `Request failed with status ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status} ${res.statusText}`;
    try {
      const data = (await res.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof data.detail === 'string' && data.detail.trim()) {
        detail = data.detail;
      } else if (Array.isArray(data.detail) && data.detail.length > 0) {
        detail = data.detail.map((item) => item.msg ?? 'Validation error').join('; ');
      }
    } catch {
      // Keep HTTP fallback message
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch('/api/health', { signal });
  return parseResponse<HealthResponse>(res);
}

export async function getCatalog(signal?: AbortSignal): Promise<CatalogResponse> {
  const res = await fetch('/api/catalog', { signal });
  return parseResponse<CatalogResponse>(res);
}

export async function getSamples(signal?: AbortSignal): Promise<SamplesResponse> {
  const res = await fetch('/api/samples', { signal });
  return parseResponse<SamplesResponse>(res);
}

export async function getDemoSamples(
  category: DemoCategory,
  signal?: AbortSignal,
): Promise<DemoSamplesResponse> {
  const params = new URLSearchParams({ category });
  const res = await fetch(`/api/demo/samples?${params.toString()}`, { signal });
  return parseResponse<DemoSamplesResponse>(res);
}

export async function inspectV3(
  params: {
    datasetKey: string;
    category: string;
    stressMode: StressMode;
    sampleId?: string;
    file?: File;
  },
  signal?: AbortSignal,
): Promise<InspectResponse> {
  const body = new FormData();
  body.append('dataset_key', params.datasetKey);
  body.append('category', params.category);
  body.append('stress_mode', params.stressMode);
  if (params.sampleId) {
    body.append('sample_id', params.sampleId);
  }
  if (params.file) {
    body.append('file', params.file);
  }
  const res = await fetch('/api/inspect/v3', { method: 'POST', body, signal });
  return parseResponse<InspectResponse>(res);
}

export async function inspectDemo(
  payload: InspectDemoRequest,
  signal?: AbortSignal,
): Promise<InspectResponse> {
  const res = await fetch('/api/inspect/demo', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  return parseResponse<InspectResponse>(res);
}

export async function uploadCheckpoint(
  file: File,
  signal?: AbortSignal,
): Promise<CheckpointUploadResponse> {
  const body = new FormData();
  body.append('file', file);
  const res = await fetch('/api/checkpoint/upload', { method: 'POST', body, signal });
  return parseResponse<CheckpointUploadResponse>(res);
}

export async function enrollLiveDetector(
  params: {
    files?: File[];
    preset?: 'leather';
    backbone: string;
    imageSize: number;
  },
  signal?: AbortSignal,
): Promise<EnrollResponse> {
  const body = new FormData();
  body.append('backbone', params.backbone);
  body.append('image_size', String(params.imageSize));
  if (params.preset) {
    body.append('preset', params.preset);
  }
  if (params.files) {
    for (const file of params.files) {
      body.append('files', file);
    }
  }
  const res = await fetch('/api/enroll', { method: 'POST', body, signal });
  return parseResponse<EnrollResponse>(res);
}

export async function inspectSession(
  params: {
    sessionId: string;
    stressMode: StressMode;
    sampleId?: string;
    file?: File;
  },
  signal?: AbortSignal,
): Promise<InspectResponse> {
  const body = new FormData();
  body.append('session_id', params.sessionId);
  body.append('stress_mode', params.stressMode);
  if (params.sampleId) {
    body.append('sample_id', params.sampleId);
  }
  if (params.file) {
    body.append('file', params.file);
  }
  const res = await fetch('/api/inspect/session', { method: 'POST', body, signal });
  return parseResponse<InspectResponse>(res);
}

export async function getAblations(
  filters?: { dataset?: string; kShots?: number },
  signal?: AbortSignal,
): Promise<AblationRow[]> {
  const params = new URLSearchParams();
  if (filters?.dataset) params.set('dataset', filters.dataset);
  if (filters?.kShots !== undefined) params.set('k_shots', String(filters.kShots));
  const qs = params.toString();
  const res = await fetch(`/api/benchmarks/ablations${qs ? `?${qs}` : ''}`, { signal });
  return parseResponse<AblationRow[]>(res);
}

export async function getRobustness(signal?: AbortSignal): Promise<RobustnessRow[]> {
  const res = await fetch('/api/benchmarks/robustness', { signal });
  return parseResponse<RobustnessRow[]>(res);
}

export async function getPareto(
  filters?: { dataset?: string },
  signal?: AbortSignal,
): Promise<ParetoRow[]> {
  const params = new URLSearchParams();
  if (filters?.dataset) params.set('dataset', filters.dataset);
  const qs = params.toString();
  const res = await fetch(`/api/benchmarks/pareto${qs ? `?${qs}` : ''}`, { signal });
  return parseResponse<ParetoRow[]>(res);
}

export async function getCategoryBenchmarks(
  filters?: { dataset?: string },
  signal?: AbortSignal,
): Promise<CategoryBenchmarkRow[]> {
  const params = new URLSearchParams();
  if (filters?.dataset) params.set('dataset', filters.dataset);
  const qs = params.toString();
  const res = await fetch(`/api/benchmarks/categories${qs ? `?${qs}` : ''}`, { signal });
  return parseResponse<CategoryBenchmarkRow[]>(res);
}
