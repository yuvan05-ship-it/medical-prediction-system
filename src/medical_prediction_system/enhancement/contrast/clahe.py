"""
CLAHE (Contrast Limited Adaptive Histogram Equalization) for Medical Images.

Improves local contrast while limiting noise amplification.
"""

import cv2
import numpy as np
import torch
from typing import Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class CLAHEConfig:
    """Configuration for CLAHE."""
    clip_limit: float = 2.0          # Contrast limit (higher = more contrast)
    tile_grid_size: Tuple[int, int] = (8, 8)  # Grid size for tiling
    per_channel: bool = False        # Apply per channel (for RGB) or on luminance


class CLAHEEnhancer:
    """
    CLAHE Contrast Enhancer.

    For medical images (grayscale X-rays), applies CLAHE directly.
    For RGB, converts to LAB, enhances L channel, converts back.
    """

    def __init__(self, config: Optional[CLAHEConfig] = None):
        self.config = config or CLAHEConfig()
        self._clahe = None
        self._init_clahe()

    def _init_clahe(self):
        """Initialize OpenCV CLAHE object."""
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clip_limit,
            tileGridSize=self.config.tile_grid_size,
        )

    def enhance(
        self,
        image: Union[np.ndarray, torch.Tensor],
        clip_limit: Optional[float] = None,
        tile_grid_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Apply CLAHE enhancement.

        Args:
            image: Input image (H, W), (H, W, C), or (C, H, W)
            clip_limit: Override clip limit
            tile_grid_size: Override tile grid size

        Returns:
            Enhanced image as numpy array
        """
        # Convert to numpy
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        # Handle channel dimension
        if image.ndim == 3:
            if image.shape[0] in [1, 3] and image.shape[0] < image.shape[1]:
                # (C, H, W) -> (H, W, C)
                image = np.transpose(image, (1, 2, 0))

        # Update CLAHE if parameters changed
        if clip_limit is not None or tile_grid_size is not None:
            cl = clip_limit or self.config.clip_limit
            tgs = tile_grid_size or self.config.tile_grid_size
            self._clahe = cv2.createCLAHE(clipLimit=cl, tileGridSize=tgs)

        # Ensure uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        if image.ndim == 2:
            # Grayscale
            enhanced = self._clahe.apply(image)
        elif image.ndim == 3 and image.shape[2] == 3:
            if self.config.per_channel:
                # Apply per channel (may cause color shifts)
                channels = cv2.split(image)
                enhanced_channels = [self._clahe.apply(c) for c in channels]
                enhanced = cv2.merge(enhanced_channels)
            else:
                # Convert to LAB, enhance L channel
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                l_enhanced = self._clahe.apply(l)
                lab_enhanced = cv2.merge([l_enhanced, a, b])
                enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        return enhanced

    def enhance_batch(
        self,
        images: Union[np.ndarray, torch.Tensor],
        **kwargs
    ) -> np.ndarray:
        """Enhance a batch of images."""
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu().numpy()

        results = []
        for img in images:
            results.append(self.enhance(img, **kwargs))
        return np.stack(results)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Convenience function for single-image CLAHE."""
    enhancer = CLAHEEnhancer(CLAHEConfig(clip_limit=clip_limit, tile_grid_size=tile_grid_size))
    return enhancer.enhance(image)