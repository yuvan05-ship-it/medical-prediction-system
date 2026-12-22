/** Grad-CAM overlay with opacity slider */

import { useState } from 'react';
import { base64ToDataUrl } from '../utils/base64';
import { Slider } from './ui';

interface GradCAMOverlayProps {
  original: string;
  gradcam: string | null;
  visible: boolean;
  onToggle: (visible: boolean) => void;
  label?: string;
}

export function GradCAMOverlay({
  original,
  gradcam,
  visible,
  onToggle,
  label = 'Grad-CAM Overlay',
}: GradCAMOverlayProps) {
  const [opacity, setOpacity] = useState(50);

  if (!gradcam || !visible) {
    return (
      <button
        onClick={() => onToggle(true)}
        className="btn-secondary w-full flex items-center justify-center gap-2"
        aria-label={`Show ${label}`}
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
        </svg>
        Show {label}
      </button>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="font-semibold text-gray-900 dark:text-gray-100">{label}</h3>
        </div>
        <button
          onClick={() => onToggle(false)}
          className="btn-secondary text-sm"
          aria-label={`Hide ${label}`}
        >
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
          Hide
        </button>
      </div>

      <div className="relative aspect-square max-w-md mx-auto rounded-lg overflow-hidden bg-gray-100 dark:bg-gray-800">
        {/* Base image */}
        <img
          src={base64ToDataUrl(original)}
          alt="Enhanced medical image"
          className="absolute inset-0 w-full h-full object-cover"
        />
        {/* Heatmap overlay */}
        <img
          src={base64ToDataUrl(gradcam)}
          alt={`${label} heatmap`}
          className="absolute inset-0 w-full h-full object-cover mix-blend-multiply"
          style={{ opacity: opacity / 100 }}
        />
      </div>

      <Slider
        label={`Heatmap Opacity: ${opacity}%`}
        min={0}
        max={100}
        step={5}
        value={opacity}
        onChange={setOpacity}
      />
    </div>
  );
}