"""
Non-Local Means (NLM) Denoising for Medical Images.

Classic denoising algorithm that averages similar patches across the image.
Fast, no training required, good baseline.
"""

import cv2
import numpy as np
import torch
from typing import Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class NLMConfig:
    """Configuration for NLM denoising."""
    h: float = 10.0              # Filter strength (higher = more denoising)
    template_window_size: int = 7  # Patch size for similarity (odd)
    search_window_size: int = 21   # Search window size (odd)
    use_gpu: bool = False          # Use OpenCV CUDA if available


class NLMDenoiser:
    """
    Non-Local Means Denoiser.

    Uses OpenCV's fastNlMeansDenoising for grayscale
    and fastNlMeansDenoisingColored for RGB images.
    """

    def __init__(self, config: Optional[NLMConfig] = None):
        self.config = config or NLMConfig()
        self._validate_config()

    def _validate_config(self):
        """Validate configuration parameters."""
        assert self.config.template_window_size % 2 == 1, "template_window_size must be odd"
        assert self.config.search_window_size % 2 == 1, "search_window_size must be odd"
        assert self.config.template_window_size < self.config.search_window_size, \
            "template_window_size must be smaller than search_window_size"
        assert self.config.h > 0, "h must be positive"

    def denoise(
        self,
        image: Union[np.ndarray, torch.Tensor],
        h: Optional[float] = None,
    ) -> np.ndarray:
        """
        Denoise image using NLM.

        Args:
            image: Input image (H, W) or (H, W, C) or (C, H, W)
            h: Override filter strength

        Returns:
            Denoised image as numpy array (H, W) or (H, W, C)
        """
        # Convert to numpy
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        # Handle channel dimension
        if image.ndim == 3:
            if image.shape[0] in [1, 3] and image.shape[0] < image.shape[1]:
                # (C, H, W) -> (H, W, C)
                image = np.transpose(image, (1, 2, 0))

        h = h or self.config.h

        # Ensure uint8 for OpenCV
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        if image.ndim == 2:
            # Grayscale
            denoised = cv2.fastNlMeansDenoising(
                image,
                None,
                h=h,
                templateWindowSize=self.config.template_window_size,
                searchWindowSize=self.config.search_window_size,
            )
        elif image.ndim == 3 and image.shape[2] == 3:
            # Color
            denoised = cv2.fastNlMeansDenoisingColored(
                image,
                None,
                h=h,
                hColor=h,
                templateWindowSize=self.config.template_window_size,
                searchWindowSize=self.config.search_window_size,
            )
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        return denoised

    def denoise_batch(
        self,
        images: Union[np.ndarray, torch.Tensor],
        h: Optional[float] = None,
    ) -> np.ndarray:
        """Denoise a batch of images."""
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu().numpy()

        results = []
        for img in images:
            results.append(self.denoise(img, h))
        return np.stack(results)


class FastNLMDenoiser(NLMDenoiser):
    """
    Fast NLM using OpenCV's optimized implementation.
    Automatically uses multi-threading.
    """
    pass


def estimate_noise_level(image: np.ndarray) -> float:
    """
    Estimate noise level (sigma) from image using MAD estimator.

    Args:
        image: Grayscale image (H, W)

    Returns:
        Estimated noise standard deviation
    """
    # Use median absolute deviation of high-frequency wavelet coefficients
    # Simplified: use Laplacian
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    sigma = np.median(np.abs(laplacian)) / 0.6745
    return float(sigma)


def adaptive_nlm(
    image: np.ndarray,
    h_scale: float = 1.0,
    **kwargs
) -> np.ndarray:
    """
    Adaptive NLM with automatic h parameter based on noise estimation.

    Args:
        image: Input image
        h_scale: Scale factor for estimated noise level
        **kwargs: Additional NLMConfig parameters

    Returns:
        Denoised image
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    sigma = estimate_noise_level(gray)
    h = sigma * h_scale

    config = NLMConfig(h=h, **kwargs)
    denoiser = NLMDenoiser(config)
    return denoiser.denoise(image)