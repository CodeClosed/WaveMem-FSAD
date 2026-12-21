import { useId } from 'react';

export interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
  formatValue?: (val: number) => string;
  hint?: string;
  disabled?: boolean;
  className?: string;
}

export function SliderControl({
  label,
  value,
  min,
  max,
  step,
  onChange,
  formatValue = (v) => v.toFixed(2),
  hint,
  disabled = false,
  className = '',
}: SliderControlProps) {
  const id = useId();
  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;

  return (
    <div className={`flex flex-col gap-1.5 ${className}`.trim()}>
      <div className="flex items-center justify-between gap-2">
        <label htmlFor={id} className="text-[12px] font-medium text-[var(--ink-secondary)]">
          {label}
        </label>
        <span className="tabular-nums-mono text-[12px] font-semibold text-[var(--ink-primary)]">
          {formatValue(value)}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        className="wm-slider"
        style={{
          background: `linear-gradient(to right, var(--accent-primary) 0%, var(--accent-primary) ${pct}%, var(--border-hairline) ${pct}%, var(--border-hairline) 100%)`,
        }}
      />
      {hint ? <span className="text-[11px] text-[var(--ink-muted)]">{hint}</span> : null}
    </div>
  );
}
