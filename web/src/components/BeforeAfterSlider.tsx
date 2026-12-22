/** Before/After image comparison slider */

import { useState, useRef } from 'react';
import { base64ToDataUrl } from '../utils/base64';

interface BeforeAfterSliderProps {
  original: string;  // Can be data URL or base64
  enhanced: string | null;
  originalLabel?: string;
  enhancedLabel?: string;
}

export function BeforeAfterSlider({
  original,
  enhanced,
  originalLabel = 'Original',
  enhancedLabel = 'Enhanced',
}: BeforeAfterSliderProps) {
  const [position, setPosition] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);

  const handleMouseMove = (e: React.MouseEvent) => {
    const container = containerRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const percent = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setPosition(percent);
  };

  const handleTouchMove = (e: React.TouchEvent) => {
    const container = containerRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const x = e.touches[0].clientX - rect.left;
    const percent = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setPosition(percent);
  };

  // Convert base64 to data URL if needed
  const getSrc = (src: string) => {
    if (src.startsWith('data:')) return src;
    return base64ToDataUrl(src);
  };

  const hasEnhanced = !!enhanced;

  return (
    <div className="relative w-full aspect-[4/3] max-h-[500px] rounded-lg overflow-hidden bg-gray-100 dark:bg-gray-800">
      <div
        ref={containerRef}
        className="absolute inset-0"
        onMouseMove={handleMouseMove}
        onMouseDown={handleMouseMove}
        onTouchMove={handleTouchMove}
        onTouchStart={handleTouchMove}
        role="slider"
        aria-label="Compare original and enhanced images"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={position}
        tabIndex={0}
      >
        {/* Original image (left side) */}
        <div className="absolute inset-0 overflow-hidden" style={{ clipPath: `polygon(0 0, ${position}% 0, ${position}% 100%, 0 100%)` }}>
          <img
            src={getSrc(original)}
            alt={`${originalLabel} image`}
            className="w-full h-full object-cover"
          />
          <div className="absolute top-3 left-3 bg-black/60 text-white px-2 py-1 rounded text-sm font-medium">
            {originalLabel}
          </div>
        </div>

        {/* Enhanced image (right side) */}
        {hasEnhanced && (
          <div className="absolute inset-0 overflow-hidden" style={{ clipPath: `polygon(${position}% 0, 100% 0, 100% 100%, ${position}% 100%)` }}>
            <img
              src={getSrc(enhanced!)}
              alt={`${enhancedLabel} image`}
              className="w-full h-full object-cover"
            />
            <div className="absolute top-3 right-3 bg-black/60 text-white px-2 py-1 rounded text-sm font-medium">
              {enhancedLabel}
            </div>
          </div>
        )}

        {/* Divider */}
        <div
          className="absolute top-0 bottom-0 w-1 bg-white/80 shadow-lg pointer-events-none"
          style={{ left: `${position}%`, transform: 'translateX(-50%)' }}
          aria-hidden="true"
        >
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 bg-white rounded-full border-2 border-primary-600 flex items-center justify-center">
            <svg className="w-3 h-3 text-primary-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
            </svg>
          </div>
        </div>

        {/* Position indicator */}
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-black/70 text-white px-3 py-1 rounded-full text-sm font-medium pointer-events-none">
          {position}% / {100 - position}%
        </div>
      </div>
    </div>
  );
}