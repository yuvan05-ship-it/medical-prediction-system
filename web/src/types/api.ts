/** API Types - matching backend Pydantic schemas exactly */

export type ModuleName = 'chest_xray' | 'retinopathy' | 'kidney' | 'ecg';

export interface ModuleInfo {
  pathologies: string[];
  input_size: [number, number];
  task_type: string;
  num_classes: number;
}

export interface ModulesResponse {
  modules: Record<ModuleName, ModuleInfo>;
}

export interface EnhanceRequest {
  image_base64: string;
  denoising_method?: 'nlm' | 'dncnn' | 'unet' | 'none';
  nlm_h?: number;
  clahe_clip_limit?: number;
  unsharp_amount?: number;
  return_intermediate?: boolean;
}

export interface EnhanceResponse {
  enhanced_image_base64: string;
  original_image_base64: string;
  intermediate_stages?: Record<string, string>;
  processing_time_ms: number;
  timings?: {
    total: number;
    enhancement: number;
    inference?: number;
  };
}

export interface PathologyPrediction {
  name: string;
  probability: number;
  prediction: 0 | 1;
  label?: string;
}

export interface GradCAMResponse {
  heatmap_base64: string;
  heatmap_raw_base64?: string;
  target_class: string;
}

export interface PredictRequest {
  image_base64: string;
  module: ModuleName;
  denoising_method?: 'nlm' | 'dncnn' | 'unet' | 'none';
  nlm_h?: number;
  clahe_clip_limit?: number;
  unsharp_amount?: number;
  threshold?: number;
  return_gradcam?: boolean;
  target_class?: string;
  tta?: boolean;
}

export interface PredictResponse {
  module: ModuleName;
  original_image_base64: string;
  enhanced_image_base64: string;
  gradcam_base64?: string;
  predictions: PathologyPrediction[];
  top_prediction?: PathologyPrediction;
  gradcam?: GradCAMResponse;
  processing_time_ms: number;
  enhancement_time_ms: number;
  inference_time_ms: number;
  gradcam_time_ms?: number;
  timings?: {
    total: number;
    enhancement: number;
    inference: number;
    gradcam?: number;
  };
}

export interface HealthResponse {
  status: string;
  version: string;
  models_loaded: Record<string, boolean>;
}

export interface ErrorResponse {
  error: string;
  detail?: string;
  code: number;
}

export interface ModelInfoResponse {
  module: ModuleName;
  backbone: string;
  num_classes: number;
  class_names: string[];
  task_type: string;
  input_size: [number, number];
}

export interface BatchPredictRequest {
  images_base64: string[];
  module: ModuleName;
  threshold?: number;
  return_gradcam?: boolean;
}

export interface EnhancementMethodsResponse {
  denoising_methods: Array<{
    name: string;
    description: string;
    parameters: string[];
    default_params: Record<string, number>;
  }>;
  contrast_methods: Array<{
    name: string;
    description: string;
    parameters: string[];
    default_params: Record<string, number>;
  }>;
  sharpening_methods: Array<{
    name: string;
    description: string;
    parameters: string[];
    default_params: Record<string, number>;
  }>;
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  type: 'predict' | 'enhance';
  module?: ModuleName;
  originalImage: string;
  enhancedImage: string;
  gradcamImage?: string;
  topPrediction?: PathologyPrediction;
  settings: PredictRequest | EnhanceRequest;
  timings?: {
    total: number;
    enhancement: number;
    inference: number;
    gradcam?: number;
  };
}