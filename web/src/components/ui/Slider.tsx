import { forwardRef, InputHTMLAttributes } from 'react';

export interface SliderProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'type' | 'onChange' | 'value' | 'min' | 'max' | 'step'> {
  label?: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  onChange: (value: number) => void;
  showValue?: boolean;
}

export const Slider = forwardRef<HTMLInputElement, SliderProps>(
  ({ label, min, max, step = 0.1, value, onChange, showValue = true, className = '', ...props }, ref) => {
    return (
      <div className="w-full">
        {label && (
          <div className="flex justify-between mb-1">
            <label className="label mb-0">{label}</label>
            {showValue && <span className="text-sm font-mono text-gray-600 dark:text-gray-400">{value}</span>}
          </div>
        )}
        <input
          ref={ref}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          className={`w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-primary-600 dark:bg-gray-700 ${className}`}
          {...props}
        />
      </div>
    );
  }
);

Slider.displayName = 'Slider';