import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Loader2, RefreshCw, X } from 'lucide-react';
import { Button, Card, Skeleton } from '../../components';
import { LocalizationCanvas } from '../canvas/LocalizationCanvas';
import {
  enrollLiveDetector,
  getCatalog,
  getDemoSamples,
  getSamples,
  inspectDemo,
  inspectSession,
  inspectV3,
  uploadCheckpoint,
} from '../../lib/api';
import type {
  BundledSample,
  DatasetCatalog,
  DemoCategory,
  DemoSampleItem,
  InspectResponse,
  InspectorTarget,
  ShotCount,
  StressMode,
} from '../../types/api';
import { ControlRail } from './ControlRail';
import { KpiStrip } from './KpiStrip';
import { MrfagGateChart } from './MrfagGateChart';
import { SampleTray } from './SampleTray';
import { V3BenchmarkStripDrawer } from './V3BenchmarkStripDrawer';
import type { ActiveSession, InspectorMode } from './types';

export interface InspectorWorkbenchProps {
  initialTarget?: InspectorTarget | null;
  onTargetConsumed?: () => void;
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

function pickBestSample(
  samples: BundledSample[],
  categoryHint?: string | null,
): BundledSample | null {
  if (samples.length === 0) return null;
  if (categoryHint) {
    const target = categoryHint.toLowerCase();
    const matchingDefect = samples.find(
      (s) => s.category_hint?.toLowerCase() === target && s.tag === 'DEFECT',
    );
    if (matchingDefect) return matchingDefect;
    const matchingAny = samples.find((s) => s.category_hint?.toLowerCase() === target);
    if (matchingAny) return matchingAny;
  }
  return samples.find((s) => s.tag === 'DEFECT') ?? samples[0];
}

export function InspectorWorkbench({
  initialTarget = null,
  onTargetConsumed,
}: InspectorWorkbenchProps) {
  // Bootstrap state
  const [bootstrapped, setBootstrapped] = useState(false);
  const [datasets, setDatasets] = useState<DatasetCatalog[]>([]);
  const [samples, setSamples] = useState<BundledSample[]>([]);
  const [leatherTests, setLeatherTests] = useState<BundledSample[]>([]);

  // Active mode & inspection inputs
  const [mode, setMode] = useState<InspectorMode>('v3');
  const [selectedDatasetKey, setSelectedDatasetKey] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('');
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [customQueryFile, setCustomQueryFile] = useState<File | null>(null);
  const [stressMode, setStressMode] = useState<StressMode>('clean');

  // Demo mode inputs
  const [demoCategory, setDemoCategory] = useState<DemoCategory>('brushed_metal');
  const [demoBackbone, setDemoBackbone] = useState('mock');
  const [demoShots, setDemoShots] = useState<ShotCount>(5);
  const [demoSamples, setDemoSamples] = useState<DemoSampleItem[]>([]);
  const [demoSampleIndex, setDemoSampleIndex] = useState(0);
  const [demoSamplesLoading, setDemoSamplesLoading] = useState(false);

  // Upload & Enroll sessions
  const [uploadingCheckpoint, setUploadingCheckpoint] = useState(false);
  const [uploadSession, setUploadSession] = useState<ActiveSession | null>(null);
  const [enrollFiles, setEnrollFiles] = useState<File[]>([]);
  const [enrollBackbone, setEnrollBackbone] = useState('vit_small_patch14_dinov2.lvd142m');
  const [enrollImageSize, setEnrollImageSize] = useState(224);
  const [enrolling, setEnrolling] = useState(false);
  const [enrollSession, setEnrollSession] = useState<ActiveSession | null>(null);

  // Client-only display controls (NEVER trigger backend requests)
  const [threshold, setThreshold] = useState(2.0);
  const [opacity, setOpacity] = useState(0.5);
  const [showBinaryMask, setShowBinaryMask] = useState(false);

  // Result & error state
  const [result, setResult] = useState<InspectResponse | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [retryCounter, setRetryCounter] = useState(0);

  const inspectAbortRef = useRef<AbortController | null>(null);
  const demoSamplesAbortRef = useRef<AbortController | null>(null);
  const lastConsumedTargetRef = useRef<string | null>(null);

  // Derived active v3 catalog entry
  const activeDataset = useMemo(
    () => datasets.find((d) => d.key === selectedDatasetKey) ?? null,
    [datasets, selectedDatasetKey],
  );
  const activeV3Entry = useMemo(
    () => activeDataset?.categories.find((c) => c.category === selectedCategory) ?? null,
    [activeDataset, selectedCategory],
  );

  // Abort any in-flight requests on unmount
  useEffect(() => {
    return () => {
      inspectAbortRef.current?.abort();
      demoSamplesAbortRef.current?.abort();
    };
  }, []);

  // Concurrent bootstrap: getCatalog() + getSamples()
  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    async function loadInitial() {
      try {
        const [catalogRes, samplesRes] = await Promise.all([
          getCatalog(controller.signal),
          getSamples(controller.signal),
        ]);
        if (!active) return;

        const nonEmptyDatasets = catalogRes.datasets.filter((d) => d.categories.length > 0);
        const bundledSamples = samplesRes.samples ?? [];
        const enrolledTests = samplesRes.leather_enrollment?.tests ?? [];

        setDatasets(catalogRes.datasets);
        setSamples(bundledSamples);
        setLeatherTests(enrolledTests);

        if (nonEmptyDatasets.length > 0) {
          const firstDs = nonEmptyDatasets[0];
          const firstCat = firstDs.categories[0];
          setSelectedDatasetKey(firstDs.key);
          setSelectedCategory(firstCat.category);
          setMode('v3');
          const best = pickBestSample(bundledSamples, firstCat.category);
          if (best) setSelectedSampleId(best.sample_id);
        } else {
          setMode('demo');
          const best = pickBestSample(bundledSamples, null);
          if (best) setSelectedSampleId(best.sample_id);
        }
      } catch (err) {
        if (!active || isAbortError(err)) return;
        setErrorMessage(
          err instanceof Error ? err.message : 'Failed to load catalog and bundled samples.',
        );
      } finally {
        if (active) setBootstrapped(true);
      }
    }

    void loadInitial();
    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  // Handle cross-view navigation target from Benchmark Explorer
  useEffect(() => {
    if (!bootstrapped || !initialTarget) return;
    const key = `${initialTarget.datasetKey}::${initialTarget.category}`;
    if (lastConsumedTargetRef.current === key) return;
    lastConsumedTargetRef.current = key;

    const matchedDataset =
      datasets.find((d) => d.key.toLowerCase() === initialTarget.datasetKey.toLowerCase()) ??
      datasets.find((d) => d.categories.length > 0) ??
      null;

    const matchedCategory =
      matchedDataset?.categories.find(
        (c) => c.category.toLowerCase() === initialTarget.category.toLowerCase(),
      ) ??
      matchedDataset?.categories[0] ??
      null;

    setMode('v3');
    setErrorMessage(null);
    setCustomQueryFile(null);

    if (matchedDataset && matchedCategory) {
      setSelectedDatasetKey(matchedDataset.key);
      setSelectedCategory(matchedCategory.category);
      const best = pickBestSample(samples, matchedCategory.category);
      if (best) setSelectedSampleId(best.sample_id);
    }

    onTargetConsumed?.();
  }, [bootstrapped, initialTarget, datasets, samples, onTargetConsumed]);

  // Reset consumed guard when target is cleared
  useEffect(() => {
    if (!initialTarget) {
      lastConsumedTargetRef.current = null;
    }
  }, [initialTarget]);

  // Load synthetic demo samples when demo mode or category changes
  useEffect(() => {
    if (!bootstrapped || mode !== 'demo') return;

    demoSamplesAbortRef.current?.abort();
    const controller = new AbortController();
    demoSamplesAbortRef.current = controller;

    setDemoSamplesLoading(true);
    getDemoSamples(demoCategory, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setDemoSamples(res.samples);
        if (res.samples.length > 0 && demoSampleIndex >= res.samples.length) {
          setDemoSampleIndex(0);
        }
      })
      .catch((err) => {
        if (isAbortError(err)) return;
        setErrorMessage(
          err instanceof Error ? err.message : 'Failed to load synthetic demo samples.',
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setDemoSamplesLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [bootstrapped, mode, demoCategory]);

  // Run inspection whenever server-side inputs change (threshold/opacity/showBinaryMask excluded!)
  useEffect(() => {
    if (!bootstrapped) return;

    let task: ((signal: AbortSignal) => Promise<InspectResponse>) | null = null;

    if (mode === 'v3') {
      if (!selectedDatasetKey || !selectedCategory) return;
      if (!customQueryFile && !selectedSampleId) return;
      task = (signal) =>
        inspectV3(
          {
            datasetKey: selectedDatasetKey,
            category: selectedCategory,
            stressMode,
            sampleId: customQueryFile ? undefined : (selectedSampleId ?? undefined),
            file: customQueryFile ?? undefined,
          },
          signal,
        );
    } else if (mode === 'demo') {
      task = (signal) =>
        inspectDemo(
          {
            category: demoCategory,
            backbone: demoBackbone,
            k_shots: demoShots,
            sample_index: demoSampleIndex,
            stress_mode: stressMode,
          },
          signal,
        );
    } else if (mode === 'upload') {
      if (!uploadSession) return;
      if (!customQueryFile && !selectedSampleId) return;
      task = (signal) =>
        inspectSession(
          {
            sessionId: uploadSession.sessionId,
            stressMode,
            sampleId: customQueryFile ? undefined : (selectedSampleId ?? undefined),
            file: customQueryFile ?? undefined,
          },
          signal,
        );
    } else if (mode === 'enroll') {
      if (!enrollSession) return;
      if (!customQueryFile && !selectedSampleId) return;
      task = (signal) =>
        inspectSession(
          {
            sessionId: enrollSession.sessionId,
            stressMode,
            sampleId: customQueryFile ? undefined : (selectedSampleId ?? undefined),
            file: customQueryFile ?? undefined,
          },
          signal,
        );
    }

    if (!task) return;

    inspectAbortRef.current?.abort();
    const controller = new AbortController();
    inspectAbortRef.current = controller;

    setInspectLoading(true);
    setErrorMessage(null);

    task(controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setResult(res);
      })
      .catch((err) => {
        if (isAbortError(err)) return;
        setErrorMessage(err instanceof Error ? err.message : 'Inspection request failed.');
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setInspectLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [
    bootstrapped,
    mode,
    selectedDatasetKey,
    selectedCategory,
    selectedSampleId,
    customQueryFile,
    stressMode,
    demoCategory,
    demoBackbone,
    demoShots,
    demoSampleIndex,
    uploadSession,
    enrollSession,
    retryCounter,
  ]);

  const handleModeChange = useCallback((next: InspectorMode) => {
    setMode(next);
    setErrorMessage(null);
  }, []);

  const handleDatasetChange = useCallback(
    (datasetKey: string) => {
      setSelectedDatasetKey(datasetKey);
      const ds = datasets.find((d) => d.key === datasetKey);
      const nextCat = ds?.categories[0]?.category ?? '';
      setSelectedCategory(nextCat);
      setCustomQueryFile(null);
      if (nextCat) {
        const best = pickBestSample(samples, nextCat);
        if (best) setSelectedSampleId(best.sample_id);
      }
    },
    [datasets, samples],
  );

  const handleCategoryChange = useCallback(
    (category: string) => {
      setSelectedCategory(category);
      setCustomQueryFile(null);
      const best = pickBestSample(samples, category);
      if (best) setSelectedSampleId(best.sample_id);
    },
    [samples],
  );

  const handleSelectSample = useCallback((sample: BundledSample) => {
    setCustomQueryFile(null);
    setSelectedSampleId(sample.sample_id);
  }, []);

  const handleUploadQueryFile = useCallback((file: File) => {
    setCustomQueryFile(file);
  }, []);

  const handleUploadCheckpoint = useCallback(async (file: File) => {
    setUploadingCheckpoint(true);
    setErrorMessage(null);
    try {
      const res = await uploadCheckpoint(file);
      const session: ActiveSession = {
        source: 'upload',
        sessionId: res.session_id,
        label: res.filename,
        backbone: res.backbone_name,
        imageSize: res.image_size,
        memoryMb: res.memory_mb,
        retainedPatches: res.retained_patches,
        hasGate: res.has_gate,
        uploadMeta: res,
      };
      setUploadSession(session);
      setMode('upload');
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Checkpoint upload failed.');
    } finally {
      setUploadingCheckpoint(false);
    }
  }, []);

  const handleRunEnroll = useCallback(async () => {
    if (enrollFiles.length === 0) return;
    setEnrolling(true);
    setErrorMessage(null);
    try {
      const res = await enrollLiveDetector({
        files: enrollFiles,
        backbone: enrollBackbone,
        imageSize: enrollImageSize,
      });
      const session: ActiveSession = {
        source: 'enroll',
        sessionId: res.session_id,
        label: `${res.num_shots}-shot custom (${res.backbone === 'mock' ? 'mock' : 'DINOv2'})`,
        backbone: res.backbone,
        imageSize: res.image_size,
        memoryMb: res.memory_mb,
        retainedPatches: res.retained_patches,
        numShots: res.num_shots,
        fitSeconds: res.fit_seconds,
        isLeatherPreset: false,
        meanSubbandGates: res.mean_subband_gates,
        enrollMeta: res,
      };
      setEnrollSession(session);
      setMode('enroll');
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Live enrollment failed.');
    } finally {
      setEnrolling(false);
    }
  }, [enrollFiles, enrollBackbone, enrollImageSize]);

  const handleRunLeatherPreset = useCallback(async () => {
    setEnrolling(true);
    setErrorMessage(null);
    try {
      const res = await enrollLiveDetector({
        preset: 'leather',
        backbone: enrollBackbone,
        imageSize: enrollImageSize,
      });
      const session: ActiveSession = {
        source: 'enroll',
        sessionId: res.session_id,
        label: 'Leather 3-shot preset',
        backbone: res.backbone,
        imageSize: res.image_size,
        memoryMb: res.memory_mb,
        retainedPatches: res.retained_patches,
        numShots: res.num_shots,
        fitSeconds: res.fit_seconds,
        isLeatherPreset: true,
        meanSubbandGates: res.mean_subband_gates,
        enrollMeta: res,
      };
      setEnrollSession(session);
      setMode('enroll');
      if (leatherTests.length > 0) {
        const preferred =
          leatherTests.find((s) => s.tag === 'DEFECT') ?? leatherTests[0];
        setCustomQueryFile(null);
        setSelectedSampleId(preferred.sample_id);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Leather preset enrollment failed.',
      );
    } finally {
      setEnrolling(false);
    }
  }, [enrollBackbone, enrollImageSize, leatherTests]);

  const activeGates = useMemo(() => {
    if (result?.subband_gates && Object.keys(result.subband_gates).length > 0) {
      return result.subband_gates;
    }
    if (mode === 'enroll' && enrollSession?.meanSubbandGates) {
      return enrollSession.meanSubbandGates;
    }
    if (mode === 'v3' && activeV3Entry?.metrics?.subband_gates) {
      return activeV3Entry.metrics.subband_gates as unknown as Record<string, number>;
    }
    return null;
  }, [result, mode, enrollSession, activeV3Entry]);

  const emptyStateMessage = useMemo(() => {
    if (mode === 'upload' && !uploadSession) {
      return 'Upload a .pt or .pth WaveMem checkpoint in the control rail to start inspection.';
    }
    if (mode === 'enroll' && !enrollSession) {
      return 'Add 1–5 normal reference images or click "Load Leather 3-Shot Preset" to enroll a detector.';
    }
    if (mode === 'v3' && datasets.every((d) => d.categories.length === 0)) {
      return 'No v3 checkpoints available. Switch to Demo, Upload .pt, or Live Enroll.';
    }
    return 'Select a sample image to run WaveMem-FSAD localization.';
  }, [mode, uploadSession, enrollSession, datasets]);

  return (
    <div className="flex flex-col gap-3 p-3 sm:p-4 lg:flex-row lg:items-start">
      <ControlRail
        mode={mode}
        onModeChange={handleModeChange}
        datasets={datasets}
        selectedDatasetKey={selectedDatasetKey}
        selectedCategory={selectedCategory}
        onDatasetChange={handleDatasetChange}
        onCategoryChange={handleCategoryChange}
        activeV3Entry={activeV3Entry}
        demoCategory={demoCategory}
        demoBackbone={demoBackbone}
        demoShots={demoShots}
        demoSamples={demoSamples}
        demoSampleIndex={demoSampleIndex}
        demoSamplesLoading={demoSamplesLoading}
        onDemoCategoryChange={(cat) => {
          setDemoCategory(cat);
          setDemoSampleIndex(0);
        }}
        onDemoBackboneChange={setDemoBackbone}
        onDemoShotsChange={setDemoShots}
        onDemoSampleIndexChange={setDemoSampleIndex}
        uploadingCheckpoint={uploadingCheckpoint}
        uploadSession={uploadSession}
        onUploadCheckpoint={(file) => void handleUploadCheckpoint(file)}
        enrollFiles={enrollFiles}
        enrollBackbone={enrollBackbone}
        enrollImageSize={enrollImageSize}
        enrolling={enrolling}
        enrollSession={enrollSession}
        onEnrollFilesChange={setEnrollFiles}
        onEnrollBackboneChange={setEnrollBackbone}
        onEnrollImageSizeChange={setEnrollImageSize}
        onRunEnroll={() => void handleRunEnroll()}
        onRunLeatherPreset={() => void handleRunLeatherPreset()}
        stressMode={stressMode}
        onStressModeChange={setStressMode}
        threshold={threshold}
        opacity={opacity}
        showBinaryMask={showBinaryMask}
        onThresholdChange={setThreshold}
        onOpacityChange={setOpacity}
        onShowBinaryMaskChange={setShowBinaryMask}
      />

      <section aria-label="Inspection stage" className="flex min-w-0 flex-1 flex-col gap-3">
        {errorMessage ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--status-anomaly-border)] bg-[var(--status-anomaly-soft)] px-3 py-2 text-[12px] text-[var(--status-anomaly)]"
          >
            <div className="flex min-w-0 items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="break-words font-medium">{errorMessage}</span>
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                variant="danger"
                size="sm"
                leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
                onClick={() => {
                  setErrorMessage(null);
                  setRetryCounter((c) => c + 1);
                }}
              >
                Retry
              </Button>
              <button
                type="button"
                aria-label="Dismiss error"
                onClick={() => setErrorMessage(null)}
                className="cursor-pointer rounded-[var(--radius-sm)] p-1 text-[var(--status-anomaly)] hover:bg-[#f6d9d7]"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        ) : null}

        <KpiStrip result={result} threshold={threshold} loading={!result && (inspectLoading || !bootstrapped)} />

        {/* Localization Canvas */}
        <section aria-label="Anomaly localization canvas" className="relative">
          {result ? (
            <>
              {inspectLoading ? (
                <div
                  role="status"
                  aria-live="polite"
                  className="mb-2 flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--status-info-border)] bg-[var(--status-info-soft)] px-3 py-1.5 text-[12px] font-medium text-[var(--accent-primary)]"
                >
                  <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" aria-hidden="true" />
                  <span>Updating inspection map on server…</span>
                </div>
              ) : null}
              <LocalizationCanvas
                queryPngB64={result.query_png_b64}
                pixelMap={result.pixel_map}
                spatialMap={result.spatial_map}
                freqMap={result.freq_map}
                threshold={threshold}
                opacity={opacity}
                showBinaryMask={showBinaryMask}
                queryLabel={result.query_label}
                stressMode={result.stress_mode}
              />
            </>
          ) : inspectLoading || !bootstrapped ? (
            <Card padding="sm" className="flex h-[320px] flex-col justify-between">
              <div
                role="status"
                aria-live="polite"
                className="flex flex-wrap items-center justify-between gap-2"
              >
                <div className="flex items-center gap-2 text-[12px] font-medium text-[var(--accent-primary)]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" aria-hidden="true" />
                  <span>Running WaveMem-FSAD inference on server… (first CPU pass takes ~4–9s)</span>
                </div>
                <Skeleton height={24} width={120} />
              </div>
              <div className="grid flex-1 grid-cols-2 gap-2.5 pt-3 lg:grid-cols-4">
                <Skeleton height="100%" />
                <Skeleton height="100%" />
                <Skeleton height="100%" />
                <Skeleton height="100%" />
              </div>
            </Card>
          ) : (
            <Card
              padding="md"
              className="plate-grid-bg flex h-[280px] items-center justify-center text-center"
            >
              <p className="max-w-md text-[13px] font-medium text-[var(--ink-secondary)]">
                {emptyStateMessage}
              </p>
            </Card>
          )}
        </section>

        {/* MR-FAG gate weights & optional v3 reference strip */}
        <div className="grid grid-cols-1 gap-3">
          <MrfagGateChart gates={activeGates} />
          {mode === 'v3' && activeV3Entry ? (
            <V3BenchmarkStripDrawer
              datasetLabel={activeDataset?.label ?? selectedDatasetKey}
              entry={activeV3Entry}
            />
          ) : null}
        </div>

        {/* Bundled Sample Tray */}
        {mode !== 'demo' ? (
          <SampleTray
            mode={mode}
            samples={samples}
            leatherTests={leatherTests}
            activeCategory={selectedCategory || null}
            selectedSampleId={selectedSampleId}
            customFileName={customQueryFile?.name ?? null}
            highlightLeatherTests={mode === 'enroll' && Boolean(enrollSession?.isLeatherPreset)}
            onSelectSample={handleSelectSample}
            onUploadQueryFile={handleUploadQueryFile}
            disabled={false}
          />
        ) : null}
      </section>
    </div>
  );
}
