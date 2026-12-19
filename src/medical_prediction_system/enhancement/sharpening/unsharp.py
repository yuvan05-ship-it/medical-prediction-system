"""
Unsharp Masking for Medical Image Sharpening.

Classic sharpening technique: image + amount * (image - blurred_image)
"""

import cv2
import numpy as np
import torch
from typing import Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class UnsharpConfig:
    """Configuration for Unsharp Masking."""
    kernel_size: Tuple[int, int] = (5, 5)  # Gaussian kernel size (odd)
    sigma: float = 1.0                      # Gaussian sigma
    amount: float = 1.5                     # Sharpening strength
    threshold: int = 0                      # Threshold for low-contrast regions


class UnsharpMasking:
    """
    Unsharp Masking Sharpener.

    Formula: sharpened = image + amount * (image - blurred)
    Where blurred = GaussianBlur(image, kernel_size, sigma)
    """

    def __init__(self, config: Optional[UnsharpConfig] = None):
        self.config = config or UnsharpConfig()
        self._validate_config()

    def _validate_config(self):
        """Validate configuration parameters."""
        assert self.config.kernel_size[0] % 2 == 1, "kernel_size[0] must be odd"
        assert self.config.kernel_size[1] % 2 == 1, "kernel_size[1] must be odd"
        assert self.config.sigma > 0, "sigma must be positive"
        assert self.config.amount >= 0, "amount must be non-negative"
        assert self.config.threshold >= 0, "threshold must be non-negative"

    def sharpen(
        self,
        image: Union[np.ndarray, torch.Tensor],
        amount: Optional[float] = None,
        sigma: Optional[float] = None,
        kernel_size: Optional[Tuple[int, int]] = None,
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply unsharp masking.

        Args:
            image: Input image (H, W), (H, W, C), or (C, H, W)
            amount: Override sharpening amount
            sigma: Override Gaussian sigma
            kernel_size: Override kernel size
            threshold: Override threshold

        Returns:
            Sharpened image as numpy array
        """
        # Convert to numpy
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        # Handle channel dimension
        if image.ndim == 3:
            if image.shape[0] in [1, 3] and image.shape[0] < image.shape[1]:
                # (C, H, W) -> (H, W, C)
                image = np.transpose(image, (1, 2, 0))

        # Use provided or default parameters
        amount = amount if amount is not None else self.config.amount
        sigma = sigma if sigma is not None else self.config.sigma
        kernel_size = kernel_size if kernel_size is not None else self.config.kernel_size
        threshold = threshold if threshold is not None else self.config.threshold

        # Ensure float for computation
        if image.dtype != np.float32:
            image_float = image.astype(np.float32)
            if image.max() <= 1.0:
                image_float = image_float * 255.0
        else:
            image_float = image

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image_float, kernel_size, sigma)

        # Unsharp mask
        sharpened = image_float + amount * (image_float - blurred)

        # Threshold: don't sharpen low-contrast areas
        if threshold > 0:
            diff = np.abs(image_float - blurred)
            low_contrast = diff < threshold
            sharpened[low_contrast] = image_float[low_contrast]

        # Clip and convert back
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

        return sharpened

    def sharpen_batch(
        self,
        images: Union[np.ndarray, torch.Tensor],
        **kwargs
    ) -> np.ndarray:
        """Sharpen a batch of images."""
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu().numpy()

        results = []
        for img in images:
            results.append(self.sharpen(img, **kwargs))
        return np.stack(results)


def apply_unsharp(
    image: np.ndarray,
    kernel_size: Tuple[int, int] = (5, 5),
    sigma: float = 1.0,
    amount: float = 1.5,
    threshold: int = 0,
) -> np.ndarray:
    """Convenience function for single-image unsharp masking."""
    sharpener = UnsharpMasking(UnsharpConfig(
        kernel_size=kernel_size,
        sigma=sigma,
        amount=amount,
        threshold=threshold,
    ))
    return sharpener.sharpen(image)