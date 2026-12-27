/** Prediction page — upload image, select module, run prediction */

import { useState, useCallback } from 'react';
import { FileImage, Brain, Eye, Download, RotateCcw, AlertTriangle } from 'lucide-react';
import { usePredict, useModules } from '../hooks/useApi';
import { useHistory } from '../hooks/useHistory';
import { ImageUpload } from '../components/ImageUpload';
import { SettingsPanel } from '../components/SettingsPanel';
import { BeforeAfterSlider } from '../components/BeforeAfterSlider';
import { GradCAMOverlay } from '../components/GradCAMOverlay';
import { PredictionTable } from '../components/PredictionTable';
import { ProbabilityChart } from '../components/ProbabilityChart';
import { TimingBadges } from '../components/TimingBadges';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { ReportModal } from './ReportModal';
import type { ModuleName, PredictRequest } from '../types/api';
import type { EnhancementSettings } from '../components/SettingsPanel';

interface ModuleOption {
  value: string;
  label: string;
  pathologies: string[];
}

const MODULE_OPTIONS: ModuleOption[] = [
  { value: 'chest_xray', label: 'Chest X-ray (CheXpert 14)', pathologies: ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion', 'Pneumonia', 'Pneumothorax', 'Enlarged Cardiomediastinum', 'Lung Lesion', 'Lung Opacity', 'Fracture', 'Pleural Other', 'Support Devices', 'No Finding'] },
  { value: 'retinopathy', label: 'Diabetic Retinopathy', pathologies: ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative'] },
  { value: 'kidney', label: 'Kidney Disease', pathologies: ['Normal', 'Stone', 'Cyst', 'Tumor'] },
  { value: 'ecg', label: 'ECG Classification', pathologies: ['Normal', 'AFib', 'Other Rhythm', 'Noise'] },
];

export function PredictPage() {
  const { addEntry } = useHistory();
  const { isLoading: modulesLoading } = useModules();
  const {
    mutateAsync: predict,
    data: result,
    isPending,
    error,
    reset,
  } = usePredict();
  const [selectedModule, setSelectedModule] = useState<ModuleName>('chest_xray');
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [showGradCAM, setShowGradCAM] = useState(false);
  const [showReport, setShowReport] = useState(false);
  const [enhancementSettings, setEnhancementSettings] = useState<EnhancementSettings>({
    denoise_method: 'nlm',
    denoise_strength: 0.5,
    clahe_clip_limit: 2.0,
    clahe_tile_size: 8,
    unsharp_amount: 1.0,
    unsharp_radius: 1.0,
  });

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

  const handlePredict = useCallback(async () => {
    if (!image) return;

    const formData = new FormData();
    formData.append('file', image);
    formData.append('return_gradcam', String(showGradCAM));
    formData.append('denoising_method', enhancementSettings.denoise_method);
    formData.append('nlm_h', String(enhancementSettings.denoise_strength * 10));
    formData.append('clahe_clip_limit', String(enhancementSettings.clahe_clip_limit));
    formData.append('clahe_tile_size', String(enhancementSettings.clahe_tile_size));
    formData.append('unsharp_amount', String(enhancementSettings.unsharp_amount));
    formData.append('unsharp_radius', String(enhancementSettings.unsharp_radius));

    try {
      const response = await predict({ module: selectedModule, data: formData });
      const topPrediction = response.predictions.reduce((max, p) => p.probability > max.probability ? p : max);
      addEntry({
        type: 'predict',
        module: selectedModule,
        originalImage: imagePreview!,
        enhancedImage: response.enhanced_image_base64,
        gradcamImage: response.gradcam?.heatmap_base64,
        topPrediction,
        timings: {
          total: response.processing_time_ms,
          enhancement: response.enhancement_time_ms,
          inference: response.inference_time_ms,
          gradcam: response.gradcam_time_ms ?? undefined,
        },
        settings: {
          image_base64: '',
          module: selectedModule,
          denoising_method: enhancementSettings.denoise_method,
          nlm_h: enhancementSettings.denoise_strength * 10,
          clahe_clip_limit: enhancementSettings.clahe_clip_limit,
          unsharp_amount: enhancementSettings.unsharp_amount,
          threshold: 0.5,
          return_gradcam: showGradCAM,
          tta: false,
        } as PredictRequest,
      });
    } catch (err) {
      console.error('Prediction failed:', err);
    }
  }, [image, selectedModule, showGradCAM, enhancementSettings, imagePreview, predict, addEntry]);

  const handleModuleChange = (module: ModuleName | string) => {
    setSelectedModule(module as ModuleName);
  };

  const handleSettingsChange = (newSettings: typeof enhancementSettings) => {
    setEnhancementSettings(newSettings);
  };

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">
      <DisclaimerBanner />
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        <div className="mb-6">
          <h1 className="text-3xl font-bold text-gray-900 dark:text-gray-100">Medical Prediction</h1>
          <p className="text-gray-600 dark:text-gray-400 mt-1">
            Upload a medical image and run AI-powered pathology prediction with explainability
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
            />

            <SettingsPanel
              module={selectedModule}
              modules={modulesLoading ? [] : MODULE_OPTIONS.map(m => ({ value: m.value, label: m.label }))}
              onModuleChange={handleModuleChange}
              settings={enhancementSettings}
              onSettingsChange={handleSettingsChange}
              disabled={isPending || !image}
            />

            <div className="flex gap-3">
              <button
                onClick={handlePredict}
                disabled={isPending || !image}
                className="flex-1 btn-primary"
              >
                {isPending ? (
                  <>
                    <svg className="animate-spin -ml-1 mr-2 h-4 w-4" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                    Predicting…
                  </>
                ) : (
                  <>
                    <Brain className="w-4 h-4 mr-2" />
                    Run Prediction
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
                <AlertTriangle className="w-5 h-5 flex-shrink-0 mt-0.5" />
                <div>
                  <p className="font-medium">Prediction failed</p>
                  <p className="text-xs mt-1">{error.message}</p>
                </div>
              </div>
            )}
          </div>

          {/* Center: Images & Grad-CAM */}
          <div className="lg:col-span-1 space-y-6">
            {imagePreview && (
              <div className="space-y-4">
                <BeforeAfterSlider
                  original={imagePreview}
                  enhanced={result?.enhanced_image_base64 ? `data:image/png;base64,${result.enhanced_image_base64}` : null}
                  originalLabel="Original"
                  enhancedLabel="Enhanced"
                />

                {(result?.gradcam?.heatmap_base64 || showGradCAM) && (
                  <GradCAMOverlay
                    original={imagePreview}
                    gradcam={result?.gradcam?.heatmap_base64 ? `data:image/png;base64,${result.gradcam?.heatmap_base64}` : null}
                    visible={showGradCAM}
                    onToggle={setShowGradCAM}
                    label="Grad-CAM Overlay"
                  />
                )}
              </div>
            )}

            {result && (
              <TimingBadges
                total={result.processing_time_ms}
                enhancement={result.enhancement_time_ms}
                inference={result.inference_time_ms}
                gradcam={result.gradcam_time_ms ?? undefined}
              />
            )}

            {!imagePreview && (
              <div className="text-center py-12 text-gray-500 dark:text-gray-400">
                <FileImage className="w-12 h-12 mx-auto mb-3 opacity-50" />
                <p>Upload an image to see preview and results</p>
              </div>
            )}
          </div>

          {/* Right: Results */}
          <div className="lg:col-span-1 space-y-6">
            {result ? (
              <div className="space-y-6">
                <div className="flex items-center justify-between">
                  <h2 className="text-xl font-semibold text-gray-900 dark:text-gray-100">Predictions</h2>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setShowReport(true)}
                      className="btn-secondary text-sm"
                    >
                      <Download className="w-4 h-4 mr-1" />
                      Report
                    </button>
                    <Eye
                      className={`w-5 h-5 cursor-pointer transition-colors ${showGradCAM ? 'text-primary-600' : 'text-gray-400'}`}
                      onClick={() => setShowGradCAM(!showGradCAM)}
                      aria-label={showGradCAM ? 'Hide Grad-CAM' : 'Show Grad-CAM'}
                    />
                  </div>
                </div>

                <ProbabilityChart predictions={result.predictions} height={300} />

                <PredictionTable predictions={result.predictions} />
              </div>
            ) : (
              <div className="text-center py-12 text-gray-500 dark:text-gray-400">
                <Brain className="w-12 h-12 mx-auto mb-3 opacity-50" />
                <p>Run a prediction to see results</p>
                <p className="text-sm mt-1">Select a module, upload an image, and click Predict</p>
              </div>
            )}
          </div>
        </div>
      </main>

      {showReport && result && (
        <ReportModal
          isOpen={showReport}
          onClose={() => setShowReport(false)}
          data={{
            module: selectedModule,
            timestamp: Date.now(),
            originalImage: imagePreview!,
            enhancedImage: `data:image/png;base64,${result.enhanced_image_base64}`,
            gradcamImage: result.gradcam?.heatmap_base64
              ? `data:image/png;base64,${result.gradcam.heatmap_base64}`
              : undefined,
            predictions: result.predictions,
            timings: {
              total: result.processing_time_ms / 1000,
              enhancement: result.enhancement_time_ms / 1000,
              inference: result.inference_time_ms / 1000,
              gradcam: result.gradcam_time_ms ? result.gradcam_time_ms / 1000 : undefined,
            },
            settings: enhancementSettings,
          }}
        />
      )}
    </div>
  );
}