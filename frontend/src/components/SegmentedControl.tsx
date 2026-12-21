import type { ReactNode } from 'react';

export interface SegmentedOption<T extends string | number> {
  value: T;
  label: string;
  icon?: ReactNode;
  disabled?: boolean;
}

export interface SegmentedControlProps<T extends string | number> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
  columns?: 2 | 3 | 4;
  size?: 'sm' | 'md';
  tone?: 'light' | 'shell';
  className?: string;
}

const gridColsMap: Record<2 | 3 | 4, string> = {
  2: 'grid-cols-2',
  3: 'grid-cols-3',
  4: 'grid-cols-4',
};

export function SegmentedControl<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
  columns,
  size = 'sm',
  tone = 'light',
  className = '',
}: SegmentedControlProps<T>) {
  const layoutClass = columns ? `grid ${gridColsMap[columns]}` : 'inline-flex';
  const containerTone =
    tone === 'shell'
      ? 'bg-[var(--surface-shell-deep)] border border-[var(--surface-shell-border)]'
      : 'bg-[var(--surface-subtle)] border border-[var(--border-hairline)]';

  const padClass = size === 'sm' ? 'px-2.5 py-1.5 text-[12px]' : 'px-3.5 py-2 text-[13px]';

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`${layoutClass} gap-0.5 rounded-[var(--radius-sm)] p-0.5 ${containerTone} ${className}`.trim()}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        const activeTone =
          tone === 'shell'
            ? 'bg-[var(--accent-primary)] text-white font-medium'
            : 'bg-[var(--surface-shell)] text-white font-medium';
        const idleTone =
          tone === 'shell'
            ? 'text-[var(--ink-on-shell-muted)] hover:text-white hover:bg-[var(--surface-shell-hover)]'
            : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--surface-plate)]';

        return (
          <button
            key={String(opt.value)}
            type="button"
            role="tab"
            aria-selected={active}
            disabled={opt.disabled}
            onClick={() => onChange(opt.value)}
            className={`inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-[3px] whitespace-nowrap transition-[background-color,color] duration-[150ms] disabled:cursor-not-allowed disabled:opacity-45 ${padClass} ${active ? activeTone : idleTone}`.trim()}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
