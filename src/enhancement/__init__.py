"""
Image Enhancement Pipeline for Medical Images.

Pipeline stages:
1. Denoising (NLM, DnCNN, U-Net)
2. Contrast Enhancement (CLAHE)
3. Sharpening (Unsharp Masking)
"""

from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, create_pipeline_from_config
from medical_prediction_system.enhancement.denoising.nlm import NLMDenoiser
from medical_prediction_system.enhancement.denoising.dncnn import DnCNN, create_dncnn
from medical_prediction_system.enhancement.denoising.unet import UNetDenoiser, create_unet
from medical_prediction_system.enhancement.contrast.clahe import CLAHEEnhancer
from medical_prediction_system.enhancement.sharpening.unsharp import UnsharpMasking
from medical_prediction_system.enhancement.synthetic_data.noise_models import (
    GaussianNoise,
    PoissonNoise,
    SpeckleNoise,
    RicianNoise,
    MixedNoise,
    get_noise_model,
    EVAL_NOISE_CONFIGS,
    ALL_NOISE_CONFIGS,
)
from medical_prediction_system.enhancement.synthetic_data.generator import SyntheticDataGenerator, create_synthetic_dataset
from medical_prediction_system.enhancement.evaluation import (
    EnhancementEvaluator,
    PipelineEvaluator,
    run_enhancement_benchmark,
)

__all__ = [
    "EnhancementPipeline",
    "create_pipeline_from_config",
    "NLMDenoiser",
    "DnCNN",
    "create_dncnn",
    "UNetDenoiser",
    "create_unet",
    "CLAHEEnhancer",
    "UnsharpMasking",
    "GaussianNoise",
    "PoissonNoise",
    "SpeckleNoise",
    "RicianNoise",
    "MixedNoise",
    "get_noise_model",
    "EVAL_NOISE_CONFIGS",
    "ALL_NOISE_CONFIGS",
    "SyntheticDataGenerator",
    "create_synthetic_dataset",
    "EnhancementEvaluator",
    "PipelineEvaluator",
    "run_enhancement_benchmark",
]