"""
Main Enhancement Pipeline.

Orchestrates: Denoising (NLM) -> CLAHE -> Unsharp Masking
Configurable via YAML, with single tuned NLM h value.
"""

import cv2
import numpy as np
import torch
from typing import Optional, Dict, Any, Tuple, Union, List
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from medical_prediction_system.enhancement.denoising.nlm import NLMDenoiser, NLMConfig
from medical_prediction_system.enhancement.denoising.dncnn import DnCNN
from medical_prediction_system.enhancement.denoising.unet import UNetDenoiser, create_unet
from medical_prediction_system.enhancement.contrast.clahe import CLAHEEnhancer, CLAHEConfig
from medical_prediction_system.enhancement.sharpening.unsharp import UnsharpMasking, UnsharpConfig
from medical_prediction_system.common.config import load_config


@dataclass
class PipelineResult:
    """Result of running the enhancement pipeline."""
    enhanced_image: np.ndarray
    denoised_image: Optional[np.ndarray] = None
    contrast_enhanced_image: Optional[np.ndarray] = None
    sharpened_image: Optional[np.ndarray] = None


@dataclass
class PipelineConfig:
    """Configuration for the full enhancement pipeline."""
    # Denoising
    denoising_enabled: bool = True
    denoising_method: str = "nlm"  # nlm, dncnn, unet, none
    nlm_h: float = 10.0            # Tuned NLM h value
    nlm_template_window: int = 7
    nlm_search_window: int = 21

    # Learned denoising
    dncnn_path: Optional[str] = None
    unet_path: Optional[str] = None

    # Contrast
    contrast_enabled: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # Sharpening
    sharpening_enabled: bool = True
    unsharp_kernel: Tuple[int, int] = (5, 5)
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 1.5
    unsharp_threshold: int = 0


class EnhancementPipeline:
    """
    Full image enhancement pipeline for portable X-ray devices.

    Pipeline stages (in order):
    1. Denoising (NLM / DnCNN / U-Net)
    2. Contrast Enhancement (CLAHE)
    3. Sharpening (Unsharp Masking)

    Designed for real-time use on portable devices.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self._init_components()

    def _init_components(self):
        """Initialize pipeline components."""
        # Denoising
        self.nlm = NLMDenoiser(NLMConfig(
            h=self.config.nlm_h,
            template_window_size=self.config.nlm_template_window,
            search_window_size=self.config.nlm_search_window,
        ))

        self.dncnn = None
        if self.config.dncnn_path and self.config.denoising_method == "dncnn":
            self.dncnn = create_dncnn()
            state_dict = torch.load(self.config.dncnn_path, map_location="cpu")
            self.dncnn.load_state_dict(state_dict)
            self.dncnn.eval()

        self.unet = None
        if self.config.unet_path and self.config.denoising_method == "unet":
            self.unet = create_unet()
            state_dict = torch.load(self.config.unet_path, map_location="cpu")
            self.unet.load_state_dict(state_dict)
            self.unet.eval()

        # Contrast
        self.clahe = CLAHEEnhancer(CLAHEConfig(
            clip_limit=self.config.clahe_clip_limit,
            tile_grid_size=self.config.clahe_tile_grid,
        ))

        # Sharpening
        self.unsharp = UnsharpMasking(UnsharpConfig(
            kernel_size=self.config.unsharp_kernel,
            sigma=self.config.unsharp_sigma,
            amount=self.config.unsharp_amount,
            threshold=self.config.unsharp_threshold,
        ))

    def enhance(
        self,
        image: Union[np.ndarray, torch.Tensor],
        return_intermediate: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """
        Apply full enhancement pipeline.

        Args:
            image: Input image (H, W), (H, W, C), or (C, H, W) - 0-255 or 0-1
            return_intermediate: Return intermediate results

        Returns:
            Enhanced image, optionally with intermediate stages
        """
        # Convert to numpy uint8
        img = self._to_numpy_uint8(image)

        intermediates = {"input": img.copy()} if return_intermediate else None

        # Stage 1: Denoising
        if self.config.denoising_enabled and self.config.denoising_method != "none":
            if self.config.denoising_method == "nlm":
                img = self.nlm.denoise(img)
            elif self.config.denoising_method == "dncnn" and self.dncnn is not None:
                img = self._denoise_dncnn(img)
            elif self.config.denoising_method == "unet" and self.unet is not None:
                img = self._denoise_unet(img)

            if return_intermediate:
                intermediates["denoised"] = img.copy()

        # Stage 2: CLAHE Contrast Enhancement
        if self.config.contrast_enabled:
            img = self.clahe.enhance(img)
            if return_intermediate:
                intermediates["clahe"] = img.copy()

        # Stage 3: Unsharp Masking
        if self.config.sharpening_enabled:
            img = self.unsharp.sharpen(img)
            if return_intermediate:
                intermediates["sharpened"] = img.copy()

        if return_intermediate:
            return img, intermediates
        return img

    def process(
        self,
        image: Union[np.ndarray, torch.Tensor],
        return_intermediate: bool = False,
    ) -> PipelineResult:
        """
        Process image through the full enhancement pipeline.

        Returns a PipelineResult with the enhanced image and optional
        intermediate stages. This is the API-facing entry point.
        """
        if return_intermediate:
            img, intermediates = self.enhance(image, return_intermediate=True)
            return PipelineResult(
                enhanced_image=img,
                denoised_image=intermediates.get("denoised"),
                contrast_enhanced_image=intermediates.get("clahe"),
                sharpened_image=intermediates.get("sharpened"),
            )
        img = self.enhance(image, return_intermediate=False)
        return PipelineResult(enhanced_image=img)

    def _denoise_dncnn(self, image: np.ndarray) -> np.ndarray:
        """Apply DnCNN denoising."""
        # Normalize to 0-1
        img_float = image.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_float).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            denoised = self.dncnn(img_tensor)

        denoised = denoised.squeeze().numpy()
        return (denoised * 255).astype(np.uint8)

    def _denoise_unet(self, image: np.ndarray) -> np.ndarray:
        """Apply U-Net denoising."""
        img_float = image.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_float).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            denoised = self.unet(img_tensor)

        denoised = denoised.squeeze().numpy()
        return (denoised * 255).astype(np.uint8)

    def _to_numpy_uint8(self, image: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Convert input to numpy uint8 (H, W) or (H, W, C)."""
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        # Handle channel dimension
        if image.ndim == 3:
            if image.shape[0] in [1, 3] and image.shape[0] < image.shape[1]:
                # (C, H, W) -> (H, W, C)
                image = np.transpose(image, (1, 2, 0))

        # Convert to uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        return image

    def enhance_batch(
        self,
        images: Union[np.ndarray, torch.Tensor, List[np.ndarray]],
        **kwargs
    ) -> List[np.ndarray]:
        """Enhance a batch of images."""
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu().numpy()

        if isinstance(images, list):
            pass
        elif images.ndim == 4:
            images = list(images)
        else:
            images = [images]

        results = []
        for img in images:
            results.append(self.enhance(img, **kwargs))
        return results


def create_pipeline_from_config(config_path: str) -> EnhancementPipeline:
    """Create pipeline from YAML config file."""
    cfg = load_config("enhancement", config_dir=Path(config_path).parent)

    pipeline_cfg = PipelineConfig(
        denoising_enabled=cfg.pipeline.denoising.enabled,
        denoising_method=cfg.pipeline.denoising.method,
        nlm_h=cfg.pipeline.denoising.nlm.h,
        nlm_template_window=cfg.pipeline.denoising.nlm.template_window_size,
        nlm_search_window=cfg.pipeline.denoising.nlm.search_window_size,
        contrast_enabled=cfg.pipeline.contrast.enabled,
        clahe_clip_limit=cfg.pipeline.contrast.clahe.clip_limit,
        clahe_tile_grid=tuple(cfg.pipeline.contrast.clahe.tile_grid_size),
        sharpening_enabled=cfg.pipeline.sharpening.enabled,
        unsharp_kernel=tuple(cfg.pipeline.sharpening.unsharp.kernel_size),
        unsharp_sigma=cfg.pipeline.sharpening.unsharp.sigma,
        unsharp_amount=cfg.pipeline.sharpening.unsharp.amount,
        unsharp_threshold=cfg.pipeline.sharpening.unsharp.threshold,
    )

    # Add model paths if available
    if hasattr(cfg, "denoising_training"):
        pipeline_cfg.dncnn_path = "models/enhancement/dncnn_best.pth"
        pipeline_cfg.unet_path = "models/enhancement/unet_best.pth"

    return EnhancementPipeline(pipeline_cfg)


# Convenience function for API use
def enhance_image(
    image: Union[np.ndarray, torch.Tensor, bytes],
    method: str = "nlm",
    nlm_h: float = 10.0,
    clahe_clip: float = 2.0,
    unsharp_amount: float = 1.5,
) -> np.ndarray:
    """
    Simple function for single image enhancement.

    Args:
        image: Input image (numpy, tensor, or bytes)
        method: Denoising method (nlm, none)
        nlm_h: NLM filter strength
        clahe_clip: CLAHE clip limit
        unsharp_amount: Unsharp masking amount

    Returns:
        Enhanced image as numpy array
    """
    # Handle bytes input
    if isinstance(image, bytes):
        import io
        from PIL import Image
        image = Image.open(io.BytesIO(image))
        image = np.array(image)
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    config = PipelineConfig(
        denoising_method=method,
        nlm_h=nlm_h,
        clahe_clip_limit=clahe_clip,
        unsharp_amount=unsharp_amount,
    )

    pipeline = EnhancementPipeline(config)
    return pipeline.enhance(image)