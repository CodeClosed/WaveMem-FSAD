import type { BundledSample, CheckpointUploadResponse, EnrollResponse } from '../../types/api';

export type InspectorMode = 'v3' | 'demo' | 'upload' | 'enroll';

export interface ActiveSession {
  source: 'upload' | 'enroll';
  sessionId: string;
  label: string;
  backbone: string;
  imageSize: number;
  memoryMb: number;
  retainedPatches: number;
  numShots?: number;
  fitSeconds?: number;
  hasGate?: boolean;
  isLeatherPreset?: boolean;
  meanSubbandGates?: Record<string, number>;
  uploadMeta?: CheckpointUploadResponse;
  enrollMeta?: EnrollResponse;
}

export interface SampleSelection {
  kind: 'bundled' | 'file';
  sampleId?: string;
  sample?: BundledSample;
  file?: File;
}

export const MODE_OPTIONS = [
  { value: 'v3' as const, label: 'v3' },
  { value: 'demo' as const, label: 'Demo' },
  { value: 'upload' as const, label: 'Upload .pt' },
  { value: 'enroll' as const, label: 'Live Enroll' },
];

export const BACKBONE_OPTIONS = [
  { value: 'vit_small_patch14_dinov2.lvd142m', label: 'DINOv2 ViT-S/14 (lvd142m)' },
  { value: 'mock', label: 'Mock Backbone (fast CPU)' },
] as const;

export const IMAGE_SIZE_OPTIONS = [224, 336, 448] as const;
