import type { HTMLAttributes, ReactNode } from 'react';

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  padding?: 'none' | 'sm' | 'md';
  children: ReactNode;
}

const paddingMap: Record<'none' | 'sm' | 'md', string> = {
  none: '',
  sm: 'p-3',
  md: 'p-4',
};

export function Card({ padding = 'md', className = '', children, ...props }: CardProps) {
  return (
    <div
      className={`registration-frame ${paddingMap[padding]} ${className}`.trim()}
      {...props}
    >
      {children}
    </div>
  );
}
