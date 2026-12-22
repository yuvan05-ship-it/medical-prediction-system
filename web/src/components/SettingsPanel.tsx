/** Collapsible settings panel for enhancement and prediction parameters */

import { useState } from 'react';
import { ChevronDown, SlidersHorizontal } from 'lucide-react';
import { Select, Slider } from './ui';
import type { ModuleName } from '../types/api';

export interface EnhancementSettings {
  denoise_method: 'nlm' | 'dncnn' | 'unet';
  denoise_strength: number;
  clahe_clip_limit: number;
  clahe_tile_size: number;
  unsharp_amount: number;
  unsharp_radius: number;
}

interface SettingsPanelProps {
  module: ModuleName | string;
  modules: { value: string; label: string }[];
  onModuleChange: (module: ModuleName | string) => void;
  settings: EnhancementSettings;
  onSettingsChange: (settings: EnhancementSettings) => void;
  disabled?: boolean;
}

const DENOISING_OPTIONS = [
  { value: 'nlm', label: 'Non-Local Means (NLM)' },
  { value: 'dncnn', label: 'DnCNN (Deep Learning)' },
  { value: 'unet', label: 'U-Net (Deep Learning)' },
];

export function SettingsPanel({
  module,
  modules,
  onModuleChange,
  settings,
  onSettingsChange,
  disabled,
}: SettingsPanelProps) {
  const [isOpen, setIsOpen] = useState(true);

  const handleChange = (key: string, value: string | number) => {
    onSettingsChange({ ...settings, [key]: value } as typeof settings);
  };

  const isNLM = settings.denoise_method === 'nlm';

  return (
    <div className="card">
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        className="w-full flex items-center justify-between p-4"
        aria-expanded={isOpen}
      >
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-5 h-5 text-gray-600 dark:text-gray-400" />
          <span className="font-medium text-gray-900 dark:text-gray-100">
            Enhancement Settings
          </span>
        </div>
        <ChevronDown
          className={`w-5 h-5 text-gray-500 transition-transform ${isOpen ? 'rotate-180' : ''}`}
          aria-hidden="true"
        />
      </button>

      {isOpen && (
        <div className="border-t border-gray-200 dark:border-gray-700 p-4 space-y-4 animate-in slide-in-from-top-2">
          <div className="grid gap-4 sm:grid-cols-2">
            <Select
              label="Denoising Method"
              value={settings.denoise_method}
              onChange={(e) => handleChange('denoise_method', e.target.value)}
              options={DENOISING_OPTIONS}
              disabled={disabled}
            />
            <Select
              label="Module"
              value={module}
              onChange={(e) => onModuleChange(e.target.value)}
              options={modules}
              disabled={disabled}
            />
          </div>

          {isNLM && (
            <Slider
              label="NLM Strength"
              min={0.1}
              max={1}
              step={0.05}
              value={settings.denoise_strength}
              onChange={(v) => handleChange('denoise_strength', v)}
              disabled={disabled}
            />
          )}

          <div className="grid gap-4 sm:grid-cols-2">
            <Slider
              label="CLAHE Clip Limit"
              min={0.5}
              max={8}
              step={0.1}
              value={settings.clahe_clip_limit}
              onChange={(v) => handleChange('clahe_clip_limit', v)}
              disabled={disabled}
            />
            <Slider
              label="CLAHE Tile Size"
              min={4}
              max={32}
              step={4}
              value={settings.clahe_tile_size}
              onChange={(v) => handleChange('clahe_tile_size', v)}
              disabled={disabled}
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <Slider
              label="Unsharp Amount"
              min={0.1}
              max={3}
              step={0.1}
              value={settings.unsharp_amount}
              onChange={(v) => handleChange('unsharp_amount', v)}
              disabled={disabled}
            />
            <Slider
              label="Unsharp Radius"
              min={0.5}
              max={3}
              step={0.1}
              value={settings.unsharp_radius}
              onChange={(v) => handleChange('unsharp_radius', v)}
              disabled={disabled}
            />
          </div>
        </div>
      )}
    </div>
  );
}