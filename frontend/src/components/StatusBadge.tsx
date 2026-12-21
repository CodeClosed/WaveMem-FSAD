import type { ReactNode } from 'react';

export type BadgeTone = 'normal' | 'anomaly' | 'warning' | 'info' | 'neutral' | 'shell';

export interface StatusBadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  icon?: ReactNode;
  className?: string;
  mono?: boolean;
}

const toneClasses: Record<BadgeTone, string> = {
  normal:
    'bg-[var(--status-normal-soft)] text-[var(--status-normal)] border border-[var(--status-normal-border)]',
  anomaly:
    'bg-[var(--status-anomaly-soft)] text-[var(--status-anomaly)] border border-[var(--status-anomaly-border)]',
  warning:
    'bg-[var(--status-warning-soft)] text-[var(--status-warning)] border border-[var(--status-warning-border)]',
  info:
    'bg-[var(--status-info-soft)] text-[var(--accent-primary)] border border-[var(--status-info-border)]',
  neutral:
    'bg-[var(--surface-subtle)] text-[var(--ink-secondary)] border border-[var(--border-hairline)]',
  shell:
    'bg-[var(--surface-shell-deep)] text-[var(--ink-on-shell)] border border-[var(--surface-shell-border)]',
};

export function StatusBadge({
  tone = 'neutral',
  children,
  icon,
  className = '',
  mono = false,
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-[var(--radius-sm)] px-2 py-0.5 text-[11px] font-semibold leading-4 whitespace-nowrap ${mono ? 'tabular-nums-mono' : ''} ${toneClasses[tone]} ${className}`.trim()}
    >
      {icon}
      {children}
    </span>
  );
}
