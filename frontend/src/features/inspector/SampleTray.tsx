import { useMemo, useRef } from 'react';
import { Sparkles, Upload } from 'lucide-react';
import { Button, Card, StatusBadge } from '../../components';
import type { BadgeTone } from '../../components';
import type { BundledSample, SampleTag } from '../../types/api';
import type { InspectorMode } from './types';

export interface SampleTrayProps {
  mode: InspectorMode;
  samples: BundledSample[];
  leatherTests: BundledSample[];
  activeCategory: string | null;
  selectedSampleId: string | null;
  customFileName: string | null;
  highlightLeatherTests: boolean;
  onSelectSample: (sample: BundledSample) => void;
  onUploadQueryFile: (file: File) => void;
  disabled?: boolean;
}

const tagToneMap: Record<SampleTag, BadgeTone> = {
  GOOD: 'normal',
  DEFECT: 'anomaly',
  REF: 'info',
};

export function SampleTray({
  mode,
  samples,
  leatherTests,
  activeCategory,
  selectedSampleId,
  customFileName,
  highlightLeatherTests,
  onSelectSample,
  onUploadQueryFile,
  disabled = false,
}: SampleTrayProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const orderedSamples = useMemo(() => {
    const target = mode === 'v3' && activeCategory ? activeCategory.toLowerCase() : null;
    if (!target) return samples;
    const matching: BundledSample[] = [];
    const rest: BundledSample[] = [];
    for (const s of samples) {
      if (s.category_hint && s.category_hint.toLowerCase() === target) {
        matching.push(s);
      } else {
        rest.push(s);
      }
    }
    return [...matching, ...rest];
  }, [samples, activeCategory, mode]);

  const matchingCount = useMemo(() => {
    if (mode !== 'v3' || !activeCategory) return 0;
    const target = activeCategory.toLowerCase();
    return samples.filter((s) => s.category_hint?.toLowerCase() === target).length;
  }, [samples, activeCategory, mode]);

  const showLeatherSection = highlightLeatherTests && leatherTests.length > 0;

  return (
    <Card padding="sm" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h3 className="text-[13px] font-semibold text-[var(--ink-primary)]">
            Query Sample Tray
          </h3>
          {mode === 'v3' && matchingCount > 0 && activeCategory ? (
            <StatusBadge tone="info">
              {matchingCount} {activeCategory} match{matchingCount > 1 ? 'es' : ''}
            </StatusBadge>
          ) : (
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-muted)]">
              {samples.length} bundled
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {customFileName ? (
            <StatusBadge tone="warning" className="max-w-[180px] truncate">
              {customFileName}
            </StatusBadge>
          ) : null}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="sr-only"
            aria-label="Upload custom query image"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                onUploadQueryFile(file);
              }
              e.target.value = '';
            }}
          />
          <Button
            variant="secondary"
            size="sm"
            disabled={disabled}
            leftIcon={<Upload className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={() => fileInputRef.current?.click()}
          >
            Upload query
          </Button>
        </div>
      </div>

      {showLeatherSection ? (
        <div
          className="flex flex-col gap-2 rounded-[var(--radius-sm)] border border-[var(--status-info-border)] bg-[var(--status-info-soft)] p-2.5"
          data-testid="leather-test-tray"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[var(--accent-primary)]">
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              Enrolled Leather Test Images
            </span>
            <span className="tabular-nums-mono text-[11px] text-[var(--ink-secondary)]">
              Click to inspect
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
            {leatherTests.map((sample) => (
              <SampleTile
                key={`leather-${sample.sample_id}`}
                sample={sample}
                selected={selectedSampleId === sample.sample_id && !customFileName}
                highlighted
                disabled={disabled}
                onSelect={onSelectSample}
              />
            ))}
          </div>
        </div>
      ) : null}

      {orderedSamples.length === 0 ? (
        <p className="py-4 text-center text-[12px] text-[var(--ink-muted)]">
          No bundled test images available. Upload a custom query image above to run inspection.
        </p>
      ) : (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 md:grid-cols-5 xl:grid-cols-6">
          {orderedSamples.map((sample) => {
            const isMatch =
              mode === 'v3' &&
              Boolean(activeCategory) &&
              sample.category_hint?.toLowerCase() === activeCategory?.toLowerCase();
            return (
              <SampleTile
                key={sample.sample_id}
                sample={sample}
                selected={selectedSampleId === sample.sample_id && !customFileName}
                highlighted={isMatch}
                disabled={disabled}
                onSelect={onSelectSample}
              />
            );
          })}
        </div>
      )}
    </Card>
  );
}

interface SampleTileProps {
  sample: BundledSample;
  selected: boolean;
  highlighted: boolean;
  disabled: boolean;
  onSelect: (sample: BundledSample) => void;
}

function SampleTile({
  sample,
  selected,
  highlighted,
  disabled,
  onSelect,
}: SampleTileProps) {
  const borderClass = selected
    ? 'border-[var(--accent-primary)] ring-2 ring-[var(--accent-primary-ring)] bg-[var(--accent-primary-soft)]'
    : highlighted
      ? 'border-[var(--status-info-border)] bg-[var(--surface-plate)] hover:border-[var(--accent-primary)]'
      : 'border-[var(--border-hairline)] bg-[var(--surface-plate)] hover:border-[var(--border-strong)]';

  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => onSelect(sample)}
      aria-pressed={selected}
      className={`group flex cursor-pointer flex-col overflow-hidden rounded-[var(--radius-sm)] border text-left transition-[border-color,background-color,box-shadow] duration-[150ms] disabled:cursor-not-allowed disabled:opacity-75 ${borderClass}`}
    >
      <div className="relative aspect-square w-full overflow-hidden bg-[var(--surface-subtle)]">
        <img
          src={sample.url}
          alt={sample.label}
          className="h-full w-full object-cover transition-transform duration-[150ms] group-hover:scale-[1.03]"
        />
        <span className="absolute top-1 left-1">
          <StatusBadge tone={tagToneMap[sample.tag]} className="px-1.5 py-0 text-[10px]">
            {sample.tag}
          </StatusBadge>
        </span>
      </div>
      <div className="flex flex-col gap-0.5 px-1.5 py-1">
        <span className="truncate text-[11px] font-medium text-[var(--ink-primary)]">
          {sample.label}
        </span>
        <span className="truncate text-[10px] text-[var(--ink-muted)]">
          {sample.category_hint ?? 'general'}
        </span>
      </div>
    </button>
  );
}
