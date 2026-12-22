/** Image enhancement page — apply enhancement pipeline without prediction */

import { useState, useCallback } from 'react';
import { Download, RotateCcw, Sparkles, SlidersHorizontal } from 'lucide-react';
import { useEnhance } from '../hooks/useApi';
import { useHistory } from '../hooks/useHistory';
import { ImageUpload } from '../components/ImageUpload';
import { SettingsPanel } from '../components/SettingsPanel';
import { BeforeAfterSlider } from '../components/BeforeAfterSlider';
import { TimingBadges } from '../components/TimingBadges';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import type { ModuleName, EnhanceRequest } from '../types/api';

interface EnhancementSettings {
  denoise_method: 'nlm' | 'dncnn' | 'unet';
  denoise_strength: number;
  clahe_clip_limit: number;
  clahe_tile_size: number;
  unsharp_amount: number;
  unsharp_radius: number;
}

const DEFAULT_SETTINGS: EnhancementSettings = {
  denoise_method: 'nlm',
  denoise_strength: 0.5,
  clahe_clip_limit: 2.0,
  clahe_tile_size: 8,
  unsharp_amount: 1.0,
  unsharp_radius: 1.0,
};

export function EnhancePage() {
  const { addEntry } = useHistory();
  const {
    mutateAsync: enhance,
    data: result,
    isPending,
    error,
    reset,
  } = useEnhance();
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [settings, setSettings] = useState<EnhancementSettings>(DEFAULT_SETTINGS);
  const [showSettings, setShowSettings] = useState(true);

  const handleImageSelect = useCallback((file: File) => {
    setImage(file);
    setImagePreview(URL.createObjectURL(file));
    reset();
  }, [reset]);

  const handleImageClear = useCallback(() => {
    setImage(null);
    setImagePreview(null);
    reset();
  }, [reset]);

  const handleEnhance = useCallback(async () => {
    if (!image) return;

    const formData = new FormData();
    formData.append('file', image);
    formData.append('denoise_method', settings.denoise_method);
    formData.append('denoise_strength', String(settings.denoise_strength));
    formData.append('clahe_clip_limit', String(settings.clahe_clip_limit));
    formData.append('clahe_tile_size', String(settings.clahe_tile_size));
    formData.append('unsharp_amount', String(settings.unsharp_amount));
    formData.append('unsharp_radius', String(settings.unsharp_radius));

    try {
      const response = await enhance(formData);
      addEntry({
        type: 'enhance',
        module: 'enhance_only' as ModuleName,
        originalImage: imagePreview!,
        enhancedImage: response.enhanced_image_base64,
        topPrediction: undefined,
        timings: response.timings ? {
          total: response.timings.total,
          enhancement: response.timings.enhancement,
          inference: response.timings.inference ?? 0,
        } : undefined,
        settings: {
          image_base64: '',
          denoising_method: settings.denoise_method,
          nlm_h: settings.denoise_strength * 10,
          clahe_clip_limit: settings.clahe_clip_limit,
          unsharp_amount: settings.unsharp_amount,
          return_intermediate: false,
        } as EnhanceRequest,
      });
    } catch (err) {
      console.error('Enhancement failed:', err);
    }
  }, [image, settings, imagePreview, enhance, addEntry]);

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">
      <DisclaimerBanner />
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        <div className="mb-6">
          <h1 className="text-3xl font-bold text-gray-900 dark:text-gray-100 flex items-center gap-3">
            <Sparkles className="text-primary-600" />
            Image Enhancement
          </h1>
          <p className="text-gray-600 dark:text-gray-400 mt-1">
            Apply denoising, contrast enhancement, and sharpening to medical images
          </p>
        </div>

        <div className="grid lg:grid-cols-3 gap-6">
          {/* Left: Upload & Settings */}
          <div className="lg:col-span-1 space-y-6">
            <ImageUpload
              preview={imagePreview}
              onSelect={handleImageSelect}
              onClear={handleImageClear}
              disabled={isPending}
              accept="image/*"
            />

            <div className="flex items-center justify-between">
              <h3 className="text-lg font-medium text-gray-900 dark:text-gray-100">Enhancement Pipeline</h3>
              <button
                onClick={() => setShowSettings(!showSettings)}
                className="btn-secondary text-sm flex items-center gap-1"
              >
                <SlidersHorizontal className="w-4 h-4" />
                {showSettings ? 'Hide' : 'Show'} Settings
              </button>
            </div>

            {showSettings && (
              <SettingsPanel
                module="enhance"
                modules={[{ value: 'enhance', label: 'Enhancement Only' }]}
                onModuleChange={() => {}}
                settings={settings}
                onSettingsChange={setSettings}
                disabled={isPending || !image}
              />
            )}

            <div className="flex gap-3">
              <button
                onClick={handleEnhance}
                disabled={isPending || !image}
                className="flex-1 btn-primary"
              >
                {isPending ? (
                  <>
                    <svg className="animate-spin -ml-1 mr-2 h-4 w-4" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                    Enhancing…
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4 mr-2" />
                    Enhance Image
                  </>
                )}
              </button>
              <button
                onClick={handleImageClear}
                disabled={!image && !result}
                className="btn-secondary"
                aria-label="Clear image and results"
              >
                <RotateCcw className="w-4 h-4" />
              </button>
            </div>

            {error && (
              <div className="p-3 rounded-lg bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 text-sm flex items-start gap-2" role="alert">
                <svg className="w-5 h-5 flex-shrink-0 mt-0.5" fill="currentColor" viewBox="0 0 20 20">
                  <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 001.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
                </svg>
                <div>
                  <p className="font-medium">Enhancement failed</p>
                  <p className="text-xs mt-1">{error.message}</p>
                </div>
              </div>
            )}
          </div>

          {/* Center: Before/After */}
          <div className="lg:col-span-1 space-y-6">
            {imagePreview && (
              <div className="space-y-4">
                <BeforeAfterSlider
                  original={imagePreview}
                  enhanced={result?.enhanced_image_base64 ? `data:image/png;base64,${result.enhanced_image_base64}` : null}
                  originalLabel="Original"
                  enhancedLabel="Enhanced"
                />

                {result && (
                  <div className="flex items-center justify-between">
                    <h3 className="text-lg font-medium text-gray-900 dark:text-gray-100">Timing</h3>
                    <a
                      href={`data:image/png;base64,${result.enhanced_image_base64}`}
                      download={`enhanced_${Date.now()}.png`}
                      className="btn-secondary text-sm flex items-center gap-1"
                    >
                      <Download className="w-4 h-4" />
                      Download
                    </a>
                  </div>
                )}
              </div>
            )}

            {result?.timings && (() => {
                const inferenceMs: number = result.timings.inference ?? 0;
                return (
                  <TimingBadges
                    total={result.timings.total}
                    enhancement={result.timings.enhancement}
                    inference={inferenceMs}
                    gradcam={undefined}
                  />
                );
              })()}

            {!imagePreview && (
              <div className="text-center py-12 text-gray-500 dark:text-gray-400">
                <svg className="w-12 h-12 mx-auto mb-3 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                </svg>
                <p>Upload an image to enhance</p>
              </div>
            )}
          </div>

          {/* Right: Pipeline info */}
          <div className="lg:col-span-1 space-y-6">
            <div className="bg-white dark:bg-gray-800 rounded-xl border border-gray-200 dark:border-gray-700 p-6">
              <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Enhancement Pipeline</h3>
              <div className="space-y-4 text-sm text-gray-600 dark:text-gray-400">
                <PipelineStep
                  icon="🔇"
                  title="1. Denoising"
                  description={settings.denoise_method === 'nlm'
                    ? 'Non-Local Means (NLM) — preserves edges while removing noise'
                    : settings.denoise_method === 'dncnn'
                      ? 'DnCNN — deep learning based denoising'
                      : 'U-Net — segmentation-aware denoising'}
                  strength={settings.denoise_strength}
                />
                <PipelineStep
                  icon="☀️"
                  title="2. Contrast Enhancement"
                  description="CLAHE (Contrast Limited Adaptive Histogram Equalization)"
                  strength={settings.clahe_clip_limit / 4}
                />
                <PipelineStep
                  icon="✨"
                  title="3. Sharpening"
                  description="Unsharp Masking — enhances edge detail"
                  strength={settings.unsharp_amount / 3}
                />
              </div>
            </div>

            <div className="bg-white dark:bg-gray-800 rounded-xl border border-gray-200 dark:border-gray-700 p-6">
              <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Recommended Presets</h3>
              <div className="space-y-2">
                {[
                  { name: 'Chest X-ray', settings: { denoise_method: 'nlm', denoise_strength: 0.4, clahe_clip_limit: 2.0, clahe_tile_size: 8, unsharp_amount: 0.8, unsharp_radius: 1.0 } },
                  { name: 'Retina / Fundus', settings: { denoise_method: 'dncnn', denoise_strength: 0.5, clahe_clip_limit: 3.0, clahe_tile_size: 8, unsharp_amount: 1.2, unsharp_radius: 1.5 } },
                  { name: 'Kidney Ultrasound', settings: { denoise_method: 'unet', denoise_strength: 0.6, clahe_clip_limit: 2.5, clahe_tile_size: 16, unsharp_amount: 1.0, unsharp_radius: 1.0 } },
                  { name: 'ECG Signal', settings: { denoise_method: 'nlm', denoise_strength: 0.3, clahe_clip_limit: 1.5, clahe_tile_size: 8, unsharp_amount: 0.5, unsharp_radius: 1.0 } },
                ].map((preset) => (
                  <button
                    key={preset.name}
                    onClick={() => setSettings(preset.settings as EnhancementSettings)}
                    disabled={isPending}
                    className="w-full btn-secondary text-left justify-start"
                  >
                    {preset.name}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

function PipelineStep({ icon, title, description, strength }: { icon: string; title: string; description: string; strength: number }) {
  return (
    <div className="flex items-start gap-3">
      <span className="text-2xl">{icon}</span>
      <div className="flex-1">
        <p className="font-medium text-gray-900 dark:text-gray-100">{title}</p>
        <p className="text-xs mt-0.5">{description}</p>
        <div className="mt-2 h-1.5 bg-gray-200 dark:bg-gray-700 rounded-full overflow-hidden">
          <div
            className="h-full bg-primary-600 rounded-full transition-all duration-300"
            style={{ width: `${Math.min(strength * 100, 100)}%` }}
          />
        </div>
      </div>
    </div>
  );
}