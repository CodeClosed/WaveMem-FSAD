import { useMemo, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  FileUp,
  Layers,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { Button, Card, SegmentedControl, SliderControl, StatusBadge } from '../../components';
import { STRESS_MODES } from '../../types/api';
import type {
  CategoryEntry,
  DatasetCatalog,
  DemoCategory,
  DemoSampleItem,
  ShotCount,
  StressMode,
} from '../../types/api';
import { BACKBONE_OPTIONS, IMAGE_SIZE_OPTIONS, MODE_OPTIONS } from './types';
import type { ActiveSession, InspectorMode } from './types';

export interface ControlRailProps {
  mode: InspectorMode;
  onModeChange: (next: InspectorMode) => void;

  // v3 controls
  datasets: DatasetCatalog[];
  selectedDatasetKey: string;
  selectedCategory: string;
  onDatasetChange: (datasetKey: string) => void;
  onCategoryChange: (category: string) => void;
  activeV3Entry: CategoryEntry | null;

  // demo controls
  demoCategory: DemoCategory;
  demoBackbone: string;
  demoShots: ShotCount;
  demoSamples: DemoSampleItem[];
  demoSampleIndex: number;
  demoSamplesLoading: boolean;
  onDemoCategoryChange: (cat: DemoCategory) => void;
  onDemoBackboneChange: (backbone: string) => void;
  onDemoShotsChange: (shots: ShotCount) => void;
  onDemoSampleIndexChange: (index: number) => void;

  // upload controls
  uploadingCheckpoint: boolean;
  uploadSession: ActiveSession | null;
  onUploadCheckpoint: (file: File) => void;

  // enroll controls
  enrollFiles: File[];
  enrollBackbone: string;
  enrollImageSize: number;
  enrolling: boolean;
  enrollSession: ActiveSession | null;
  onEnrollFilesChange: (files: File[]) => void;
  onEnrollBackboneChange: (backbone: string) => void;
  onEnrollImageSizeChange: (size: number) => void;
  onRunEnroll: () => void;
  onRunLeatherPreset: () => void;

  // stress mode
  stressMode: StressMode;
  onStressModeChange: (mode: StressMode) => void;

  // client-only display controls
  threshold: number;
  opacity: number;
  showBinaryMask: boolean;
  onThresholdChange: (next: number) => void;
  onOpacityChange: (next: number) => void;
  onShowBinaryMaskChange: (next: boolean) => void;
}

const SHOT_OPTIONS: readonly { value: ShotCount; label: string }[] = [
  { value: 1, label: '1-shot' },
  { value: 2, label: '2-shot' },
  { value: 5, label: '5-shot' },
];

export function ControlRail({
  mode,
  onModeChange,
  datasets,
  selectedDatasetKey,
  selectedCategory,
  onDatasetChange,
  onCategoryChange,
  activeV3Entry,
  demoCategory,
  demoBackbone,
  demoShots,
  demoSamples,
  demoSampleIndex,
  demoSamplesLoading,
  onDemoCategoryChange,
  onDemoBackboneChange,
  onDemoShotsChange,
  onDemoSampleIndexChange,
  uploadingCheckpoint,
  uploadSession,
  onUploadCheckpoint,
  enrollFiles,
  enrollBackbone,
  enrollImageSize,
  enrolling,
  enrollSession,
  onEnrollFilesChange,
  onEnrollBackboneChange,
  onEnrollImageSizeChange,
  onRunEnroll,
  onRunLeatherPreset,
  stressMode,
  onStressModeChange,
  threshold,
  opacity,
  showBinaryMask,
  onThresholdChange,
  onOpacityChange,
  onShowBinaryMaskChange,
}: ControlRailProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const groupedStressModes = useMemo(() => {
    const groups = new Map<string, (typeof STRESS_MODES)[number][]>();
    for (const item of STRESS_MODES) {
      const list = groups.get(item.group) ?? [];
      list.push(item);
      groups.set(item.group, list);
    }
    return Array.from(groups.entries());
  }, []);

  const currentDataset = datasets.find((d) => d.key === selectedDatasetKey) ?? datasets[0] ?? null;

  return (
    <aside
      aria-label="Inspector controls"
      className="flex w-full shrink-0 flex-col gap-3 lg:w-[308px]"
    >
      {/* Narrow viewport collapse trigger */}
      <button
        type="button"
        onClick={() => setMobileOpen((prev) => !prev)}
        aria-expanded={mobileOpen}
        className="registration-frame flex cursor-pointer items-center justify-between px-3 py-2 text-[13px] font-medium text-[var(--ink-primary)] lg:hidden"
      >
        <span className="inline-flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
          Inspector Controls ({MODE_OPTIONS.find((m) => m.value === mode)?.label})
        </span>
        {mobileOpen ? (
          <ChevronUp className="h-4 w-4 text-[var(--ink-muted)]" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 text-[var(--ink-muted)]" aria-hidden="true" />
        )}
      </button>

      <div className={`${mobileOpen ? 'flex' : 'hidden'} flex-col gap-3 lg:flex`}>
        {/* Mode selector & mode-specific parameters */}
        <Card padding="sm" className="flex flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <span className="text-[12px] font-semibold text-[var(--ink-primary)]">
              Inspection Mode
            </span>
            <SegmentedControl<InspectorMode>
              options={MODE_OPTIONS}
              value={mode}
              onChange={onModeChange}
              ariaLabel="Inspection mode"
              columns={2}
              size="sm"
            />
          </div>

          <div className="border-t border-[var(--border-hairline)] pt-3">
            {mode === 'v3' ? (
              <V3Controls
                datasets={datasets}
                currentDataset={currentDataset}
                selectedDatasetKey={selectedDatasetKey}
                selectedCategory={selectedCategory}
                onDatasetChange={onDatasetChange}
                onCategoryChange={onCategoryChange}
                activeV3Entry={activeV3Entry}
              />
            ) : null}

            {mode === 'demo' ? (
              <DemoControls
                demoCategory={demoCategory}
                demoBackbone={demoBackbone}
                demoShots={demoShots}
                demoSamples={demoSamples}
                demoSampleIndex={demoSampleIndex}
                demoSamplesLoading={demoSamplesLoading}
                onDemoCategoryChange={onDemoCategoryChange}
                onDemoBackboneChange={onDemoBackboneChange}
                onDemoShotsChange={onDemoShotsChange}
                onDemoSampleIndexChange={onDemoSampleIndexChange}
              />
            ) : null}

            {mode === 'upload' ? (
              <UploadControls
                uploading={uploadingCheckpoint}
                session={uploadSession}
                onUploadCheckpoint={onUploadCheckpoint}
              />
            ) : null}

            {mode === 'enroll' ? (
              <EnrollControls
                files={enrollFiles}
                backbone={enrollBackbone}
                imageSize={enrollImageSize}
                enrolling={enrolling}
                session={enrollSession}
                onFilesChange={onEnrollFilesChange}
                onBackboneChange={onEnrollBackboneChange}
                onImageSizeChange={onEnrollImageSizeChange}
                onRunEnroll={onRunEnroll}
                onRunLeatherPreset={onRunLeatherPreset}
              />
            ) : null}
          </div>
        </Card>

        {/* Robustness stress mode */}
        <Card padding="sm" className="flex flex-col gap-1.5">
          <label
            htmlFor="stress-mode-select"
            className="text-[12px] font-semibold text-[var(--ink-primary)]"
          >
            Input Perturbation (Stress Mode)
          </label>
          <select
            id="stress-mode-select"
            value={stressMode}
            onChange={(e) => onStressModeChange(e.target.value as StressMode)}
            className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)] transition-colors duration-[150ms] hover:border-[var(--accent-primary)]"
          >
            {groupedStressModes.map(([group, items]) => (
              <optgroup key={group} label={group}>
                {items.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </Card>

        {/* Client-side Display Controls */}
        <Card padding="sm" className="flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-semibold text-[var(--ink-primary)]">
              Display Controls
            </span>
            <StatusBadge tone="neutral">Client-only</StatusBadge>
          </div>

          <SliderControl
            label="Decision Threshold (z)"
            value={threshold}
            min={0.0}
            max={8.0}
            step={0.1}
            onChange={onThresholdChange}
            formatValue={(v) => v.toFixed(1)}
            hint="Updates verdict and mask synchronously without API calls"
          />

          <SliderControl
            label="Heatmap Opacity"
            value={opacity}
            min={0.1}
            max={0.9}
            step={0.05}
            onChange={onOpacityChange}
            formatValue={(v) => `${Math.round(v * 100)}%`}
          />

          <label className="flex cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] px-2.5 py-2 text-[12px] font-medium text-[var(--ink-secondary)] transition-colors duration-[150ms] hover:bg-[var(--surface-subtle)]">
            <span>Binary defect mask</span>
            <input
              type="checkbox"
              checked={showBinaryMask}
              onChange={(e) => onShowBinaryMaskChange(e.target.checked)}
              className="h-4 w-4 cursor-pointer rounded accent-[var(--accent-primary)]"
            />
          </label>
        </Card>
      </div>
    </aside>
  );
}

interface V3ControlsProps {
  datasets: DatasetCatalog[];
  currentDataset: DatasetCatalog | null;
  selectedDatasetKey: string;
  selectedCategory: string;
  onDatasetChange: (datasetKey: string) => void;
  onCategoryChange: (category: string) => void;
  activeV3Entry: CategoryEntry | null;
}

function V3Controls({
  datasets,
  currentDataset,
  selectedDatasetKey,
  selectedCategory,
  onDatasetChange,
  onCategoryChange,
  activeV3Entry,
}: V3ControlsProps) {
  if (datasets.length === 0) {
    return (
      <p className="text-[12px] text-[var(--ink-muted)]">
        No v3 checkpoints discovered on the server. Switch to Demo, Upload .pt, or Live Enroll.
      </p>
    );
  }

  const categories = currentDataset?.categories ?? [];
  const metrics = activeV3Entry?.metrics ?? null;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <label
          htmlFor="v3-dataset-select"
          className="text-[12px] font-medium text-[var(--ink-secondary)]"
        >
          Dataset
        </label>
        <select
          id="v3-dataset-select"
          value={selectedDatasetKey}
          onChange={(e) => onDatasetChange(e.target.value)}
          className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
        >
          {datasets.map((ds) => (
            <option key={ds.key} value={ds.key}>
              {ds.label} ({ds.categories.length})
            </option>
          ))}
        </select>
      </div>

      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between">
          <label
            htmlFor="v3-category-select"
            className="text-[12px] font-medium text-[var(--ink-secondary)]"
          >
            Category Checkpoint
          </label>
          <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
            {categories.length} total
          </span>
        </div>
        <select
          id="v3-category-select"
          value={selectedCategory}
          onChange={(e) => onCategoryChange(e.target.value)}
          className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
        >
          {categories.map((cat) => (
            <option key={cat.category} value={cat.category}>
              {cat.category}
            </option>
          ))}
        </select>
      </div>

      {metrics ? (
        <div className="grid grid-cols-3 gap-1.5 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] p-2">
          <div className="flex flex-col">
            <span className="text-[10px] text-[var(--ink-muted)]">I-AUROC</span>
            <span className="tabular-nums-mono text-[12px] font-semibold text-[var(--ink-primary)]">
              {(metrics.image_auroc * 100).toFixed(1)}%
            </span>
          </div>
          <div className="flex flex-col">
            <span className="text-[10px] text-[var(--ink-muted)]">P-AUROC</span>
            <span className="tabular-nums-mono text-[12px] font-semibold text-[var(--ink-primary)]">
              {(metrics.pixel_auroc * 100).toFixed(1)}%
            </span>
          </div>
          <div className="flex flex-col">
            <span className="text-[10px] text-[var(--ink-muted)]">Memory</span>
            <span className="tabular-nums-mono text-[12px] font-semibold text-[var(--ink-primary)]">
              {metrics.memory_mb.toFixed(1)} MB
            </span>
          </div>
        </div>
      ) : null}
    </div>
  );
}

interface DemoControlsProps {
  demoCategory: DemoCategory;
  demoBackbone: string;
  demoShots: ShotCount;
  demoSamples: DemoSampleItem[];
  demoSampleIndex: number;
  demoSamplesLoading: boolean;
  onDemoCategoryChange: (cat: DemoCategory) => void;
  onDemoBackboneChange: (backbone: string) => void;
  onDemoShotsChange: (shots: ShotCount) => void;
  onDemoSampleIndexChange: (index: number) => void;
}

function DemoControls({
  demoCategory,
  demoBackbone,
  demoShots,
  demoSamples,
  demoSampleIndex,
  demoSamplesLoading,
  onDemoCategoryChange,
  onDemoBackboneChange,
  onDemoShotsChange,
  onDemoSampleIndexChange,
}: DemoControlsProps) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <label
          htmlFor="demo-category-select"
          className="text-[12px] font-medium text-[var(--ink-secondary)]"
        >
          Synthetic Texture
        </label>
        <select
          id="demo-category-select"
          value={demoCategory}
          onChange={(e) => onDemoCategoryChange(e.target.value as DemoCategory)}
          className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
        >
          <option value="brushed_metal">brushed_metal</option>
          <option value="woven_grid">woven_grid</option>
        </select>
      </div>

      <div className="flex flex-col gap-1">
        <label
          htmlFor="demo-backbone-select"
          className="text-[12px] font-medium text-[var(--ink-secondary)]"
        >
          Feature Backbone
        </label>
        <select
          id="demo-backbone-select"
          value={demoBackbone}
          onChange={(e) => onDemoBackboneChange(e.target.value)}
          className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
        >
          <option value="mock">Mock Backbone (fast CPU)</option>
          <option value="vit_small_patch14_dinov2.lvd142m">DINOv2 ViT-S/14 (lvd142m)</option>
        </select>
      </div>

      <div className="flex flex-col gap-1">
        <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
          Support Shots (K)
        </span>
        <SegmentedControl<ShotCount>
          options={SHOT_OPTIONS}
          value={demoShots}
          onChange={onDemoShotsChange}
          ariaLabel="Demo support shot count"
          columns={3}
          size="sm"
        />
      </div>

      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between">
          <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
            Synthetic Query Sample
          </span>
          {demoSamplesLoading ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--ink-muted)]" aria-hidden="true" />
          ) : null}
        </div>
        {demoSamples.length > 0 ? (
          <div className="grid grid-cols-3 gap-1.5">
            {demoSamples.map((item) => {
              const active = item.index === demoSampleIndex;
              return (
                <button
                  key={item.index}
                  type="button"
                  onClick={() => onDemoSampleIndexChange(item.index)}
                  aria-pressed={active}
                  className={`flex cursor-pointer flex-col overflow-hidden rounded-[var(--radius-sm)] border text-left transition-[border-color,box-shadow] duration-[150ms] ${
                    active
                      ? 'border-[var(--accent-primary)] ring-2 ring-[var(--accent-primary-ring)]'
                      : 'border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                  }`}
                >
                  <div className="relative aspect-square w-full bg-[var(--surface-subtle)]">
                    <img
                      src={`data:image/png;base64,${item.preview_png_b64}`}
                      alt={item.label}
                      className="h-full w-full object-cover"
                    />
                    <span
                      className="absolute top-0.5 left-0.5 rounded-[2px] px-1 text-[9px] font-semibold text-white"
                      style={{
                        backgroundColor: item.is_defective
                          ? 'var(--status-anomaly)'
                          : 'var(--status-normal)',
                      }}
                    >
                      {item.is_defective ? 'DEF' : 'OK'}
                    </span>
                  </div>
                  <span className="truncate px-1 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                    {item.label}
                  </span>
                </button>
              );
            })}
          </div>
        ) : (
          <p className="text-[11px] text-[var(--ink-muted)]">
            {demoSamplesLoading ? 'Loading synthetic samples...' : 'No synthetic samples loaded.'}
          </p>
        )}
      </div>
    </div>
  );
}

interface UploadControlsProps {
  uploading: boolean;
  session: ActiveSession | null;
  onUploadCheckpoint: (file: File) => void;
}

function UploadControls({ uploading, session, onUploadCheckpoint }: UploadControlsProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadCheckpoint(file);
  };

  return (
    <div className="flex flex-col gap-3">
      <input
        ref={inputRef}
        type="file"
        accept=".pt,.pth"
        className="sr-only"
        aria-label="Upload checkpoint file"
        data-testid="checkpoint-file-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onUploadCheckpoint(file);
          e.target.value = '';
        }}
      />
      <div
        role="button"
        tabIndex={0}
        aria-label="Drop .pt or .pth checkpoint file to upload"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-[var(--radius-sm)] border border-dashed px-3 py-5 text-center transition-colors duration-[150ms] ${
          dragging
            ? 'border-[var(--accent-primary)] bg-[var(--accent-primary-soft)]'
            : 'border-[var(--border-strong)] bg-[var(--surface-inset)] hover:border-[var(--accent-primary)] hover:bg-[var(--surface-subtle)]'
        }`}
      >
        {uploading ? (
          <Loader2 className="h-5 w-5 animate-spin text-[var(--accent-primary)]" aria-hidden="true" />
        ) : (
          <FileUp className="h-5 w-5 text-[var(--accent-primary)]" aria-hidden="true" />
        )}
        <span className="text-[12px] font-medium text-[var(--ink-primary)]">
          {uploading ? 'Loading checkpoint...' : 'Drop .pt / .pth checkpoint'}
        </span>
        <span className="text-[11px] text-[var(--ink-muted)]">or click to browse local files</span>
      </div>

      {session ? (
        <div className="flex flex-col gap-1.5 rounded-[var(--radius-sm)] border border-[var(--status-normal-border)] bg-[var(--status-normal-soft)] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <StatusBadge tone="normal" icon={<Layers className="h-3 w-3" aria-hidden="true" />}>
              Session Active
            </StatusBadge>
            <span className="tabular-nums-mono text-[10px] text-[var(--ink-secondary)]">
              {session.sessionId.slice(0, 8)}
            </span>
          </div>
          <span className="truncate text-[12px] font-medium text-[var(--ink-primary)]">
            {session.label}
          </span>
          <div className="flex flex-wrap gap-x-3 gap-y-0.5 tabular-nums-mono text-[11px] text-[var(--ink-secondary)]">
            <span>{session.imageSize}px</span>
            <span>{session.memoryMb.toFixed(2)} MB</span>
            <span>{session.retainedPatches} patches</span>
          </div>
        </div>
      ) : (
        <p className="text-[11px] text-[var(--ink-muted)]">
          Upload a saved WaveMem detector checkpoint to inspect bundled or custom query images.
        </p>
      )}
    </div>
  );
}

interface EnrollControlsProps {
  files: File[];
  backbone: string;
  imageSize: number;
  enrolling: boolean;
  session: ActiveSession | null;
  onFilesChange: (files: File[]) => void;
  onBackboneChange: (backbone: string) => void;
  onImageSizeChange: (size: number) => void;
  onRunEnroll: () => void;
  onRunLeatherPreset: () => void;
}

function EnrollControls({
  files,
  backbone,
  imageSize,
  enrolling,
  session,
  onFilesChange,
  onBackboneChange,
  onImageSizeChange,
  onRunEnroll,
  onRunLeatherPreset,
}: EnrollControlsProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const appendFiles = (incoming: FileList | null) => {
    if (!incoming) return;
    const next = [...files];
    for (const f of Array.from(incoming)) {
      if (next.length >= 5) break;
      next.push(f);
    }
    onFilesChange(next);
  };

  return (
    <div className="flex flex-col gap-3">
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        aria-label="Upload normal reference images"
        onChange={(e) => {
          appendFiles(e.target.files);
          e.target.value = '';
        }}
      />

      <div
        role="button"
        tabIndex={0}
        aria-label="Drop 1 to 5 normal reference images"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          appendFiles(e.dataTransfer.files);
        }}
        className={`flex cursor-pointer flex-col items-center justify-center gap-1 rounded-[var(--radius-sm)] border border-dashed px-3 py-3.5 text-center transition-colors duration-[150ms] ${
          dragging
            ? 'border-[var(--accent-primary)] bg-[var(--accent-primary-soft)]'
            : 'border-[var(--border-strong)] bg-[var(--surface-inset)] hover:border-[var(--accent-primary)]'
        }`}
      >
        <Upload className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
        <span className="text-[12px] font-medium text-[var(--ink-primary)]">
          Add 1–5 normal references ({files.length}/5)
        </span>
        <span className="text-[11px] text-[var(--ink-muted)]">Drop images or click to select</span>
      </div>

      {files.length > 0 ? (
        <ul className="flex flex-col gap-1">
          {files.map((f, idx) => (
            <li
              key={`${f.name}-${idx}`}
              className="flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] px-2 py-1 text-[11px]"
            >
              <span className="truncate text-[var(--ink-primary)]">{f.name}</span>
              <button
                type="button"
                aria-label={`Remove ${f.name}`}
                onClick={() => onFilesChange(files.filter((_, i) => i !== idx))}
                className="cursor-pointer text-[var(--ink-muted)] hover:text-[var(--status-anomaly)]"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      ) : null}

      <div className="grid grid-cols-1 gap-2">
        <div className="flex flex-col gap-1">
          <label
            htmlFor="enroll-backbone-select"
            className="text-[12px] font-medium text-[var(--ink-secondary)]"
          >
            Backbone
          </label>
          <select
            id="enroll-backbone-select"
            value={backbone}
            onChange={(e) => onBackboneChange(e.target.value)}
            className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
          >
            {BACKBONE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-col gap-1">
          <label
            htmlFor="enroll-size-select"
            className="text-[12px] font-medium text-[var(--ink-secondary)]"
          >
            Image Size
          </label>
          <select
            id="enroll-size-select"
            value={imageSize}
            onChange={(e) => onImageSizeChange(Number(e.target.value))}
            className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-plate)] px-2.5 text-[12px] text-[var(--ink-primary)]"
          >
            {IMAGE_SIZE_OPTIONS.map((sz) => (
              <option key={sz} value={sz}>
                {sz} x {sz}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex flex-col gap-2">
        <Button
          variant="primary"
          size="sm"
          loading={enrolling}
          disabled={files.length === 0 || enrolling}
          leftIcon={<Cpu className="h-3.5 w-3.5" aria-hidden="true" />}
          onClick={onRunEnroll}
          className="w-full"
        >
          Enroll from references
        </Button>

        <Button
          variant="secondary"
          size="sm"
          loading={enrolling}
          disabled={enrolling}
          leftIcon={<Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true" />}
          onClick={onRunLeatherPreset}
          className="w-full"
        >
          Load Leather 3-Shot Preset
        </Button>
      </div>

      <p className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--surface-inset)] px-2.5 py-2 text-[11px] leading-snug text-[var(--ink-muted)]">
        Calibration note: ~2–8s for mock, ~15–30s for DINOv2 on CPU.
      </p>

      {session ? (
        <div className="flex flex-col gap-1 rounded-[var(--radius-sm)] border border-[var(--status-normal-border)] bg-[var(--status-normal-soft)] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <StatusBadge tone="normal">
              {session.numShots ?? 0}-shot Enrolled
            </StatusBadge>
            <span className="tabular-nums-mono text-[10px] text-[var(--ink-secondary)]">
              {typeof session.fitSeconds === 'number' ? `${session.fitSeconds.toFixed(1)}s` : ''}
            </span>
          </div>
          <span className="truncate text-[12px] font-medium text-[var(--ink-primary)]">
            {session.label}
          </span>
          <span className="tabular-nums-mono text-[11px] text-[var(--ink-secondary)]">
            {session.memoryMb.toFixed(2)} MB · {session.retainedPatches} patches
          </span>
        </div>
      ) : null}
    </div>
  );
}
