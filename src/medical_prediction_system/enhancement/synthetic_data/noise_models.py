"""
Noise Models for Synthetic Data Generation.

Implements realistic noise models for medical imaging:
- Gaussian: Electronic/thermal noise
- Poisson: Photon/shot noise
- Speckle: Ultrasound/coherent imaging noise
- Rician: MRI magnitude noise
- Mixed: Combination of above
"""

import numpy as np
from typing import Optional, Tuple, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class NoiseConfig:
    """Base configuration for noise models."""
    seed: int = 42


class BaseNoiseModel(ABC):
    """Abstract base class for noise models."""

    def __init__(self, config: Optional[NoiseConfig] = None):
        self.config = config or NoiseConfig()
        self.rng = np.random.default_rng(self.config.seed)

    @abstractmethod
    def add_noise(self, clean_image: np.ndarray, **params) -> np.ndarray:
        """Add noise to clean image."""
        pass

    def reset_seed(self, seed: int):
        """Reset random seed for reproducibility."""
        self.config.seed = seed
        self.rng = np.random.default_rng(seed)


class GaussianNoise(BaseNoiseModel):
    """
    Additive Gaussian Noise.

    Models electronic/thermal noise in imaging sensors.
    noisy = clean + N(0, sigma^2)
    """

    def add_noise(
        self,
        clean_image: np.ndarray,
        sigma: float = 15.0,  # Standard deviation (0-255 scale)
        **kwargs
    ) -> np.ndarray:
        """
        Add Gaussian noise.

        Args:
            clean_image: Clean image (0-255 or 0-1)
            sigma: Noise standard deviation in 0-255 scale

        Returns:
            Noisy image clipped to valid range
        """
        # Normalize sigma to image range
        if clean_image.max() <= 1.0:
            sigma_norm = sigma / 255.0
        else:
            sigma_norm = sigma

        noise = self.rng.normal(0, sigma_norm, clean_image.shape)
        noisy = clean_image + noise

        # Clip to valid range
        if clean_image.max() <= 1.0:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            noisy = np.clip(noisy, 0, 255).astype(clean_image.dtype)

        return noisy


class PoissonNoise(BaseNoiseModel):
    """
    Poisson (Shot) Noise.

    Models photon counting noise. Signal-dependent.
    noisy ~ Poisson(clean * scale) / scale
    """

    def add_noise(
        self,
        clean_image: np.ndarray,
        scale: float = 1.0,  # Photon scaling factor
        **kwargs
    ) -> np.ndarray:
        """
        Add Poisson noise.

        Args:
            clean_image: Clean image (0-255 or 0-1)
            scale: Photon count scaling (higher = less noise)

        Returns:
            Noisy image
        """
        # Scale to photon counts
        if clean_image.max() <= 1.0:
            photons = clean_image * 255.0 * scale
        else:
            photons = clean_image * scale

        # Poisson sampling
        noisy_photons = self.rng.poisson(np.maximum(photons, 0))

        # Convert back
        noisy = noisy_photons / (255.0 * scale) if clean_image.max() <= 1.0 \
            else noisy_photons / scale

        # Clip
        if clean_image.max() <= 1.0:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            noisy = np.clip(noisy, 0, 255).astype(clean_image.dtype)

        return noisy


class SpeckleNoise(BaseNoiseModel):
    """
    Multiplicative Speckle Noise.

    Models coherent imaging noise (ultrasound, SAR, OCT).
    noisy = clean * (1 + N(0, sigma^2))
    """

    def add_noise(
        self,
        clean_image: np.ndarray,
        sigma: float = 0.1,  # Speckle standard deviation
        **kwargs
    ) -> np.ndarray:
        """
        Add Speckle noise.

        Args:
            clean_image: Clean image (0-255 or 0-1)
            sigma: Speckle noise standard deviation

        Returns:
            Noisy image
        """
        noise = self.rng.normal(0, sigma, clean_image.shape)
        noisy = clean_image * (1 + noise)

        # Clip
        if clean_image.max() <= 1.0:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            noisy = np.clip(noisy, 0, 255).astype(clean_image.dtype)

        return noisy


class RicianNoise(BaseNoiseModel):
    """
    Rician Noise.

    Models MRI magnitude image noise.
    noisy = sqrt((clean + N(0, sigma^2))^2 + N(0, sigma^2)^2)
    """

    def add_noise(
        self,
        clean_image: np.ndarray,
        sigma: float = 10.0,  # Noise standard deviation (0-255 scale)
        **kwargs
    ) -> np.ndarray:
        """
        Add Rician noise.

        Args:
            clean_image: Clean image (0-255 or 0-1)
            sigma: Noise standard deviation in 0-255 scale

        Returns:
            Noisy image
        """
        # Normalize sigma
        if clean_image.max() <= 1.0:
            sigma_norm = sigma / 255.0
        else:
            sigma_norm = sigma

        # Two independent Gaussian noise components
        noise1 = self.rng.normal(0, sigma_norm, clean_image.shape)
        noise2 = self.rng.normal(0, sigma_norm, clean_image.shape)

        # Rician: sqrt((signal + n1)^2 + n2^2)
        noisy = np.sqrt((clean_image + noise1) ** 2 + noise2 ** 2)

        # Clip
        if clean_image.max() <= 1.0:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            noisy = np.clip(noisy, 0, 255).astype(clean_image.dtype)

        return noisy


class MixedNoise(BaseNoiseModel):
    """
    Mixed Noise Model.

    Combines Gaussian + Poisson + Speckle for realistic medical imaging noise.
    """

    def add_noise(
        self,
        clean_image: np.ndarray,
        gaussian_sigma: float = 15.0,
        poisson_scale: float = 1.0,
        speckle_sigma: float = 0.05,
        weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
        **kwargs
    ) -> np.ndarray:
        """
        Add mixed noise.

        Args:
            clean_image: Clean image
            gaussian_sigma: Gaussian noise sigma
            poisson_scale: Poisson scale factor
            speckle_sigma: Speckle noise sigma
            weights: Weights for (gaussian, poisson, speckle)

        Returns:
            Noisy image
        """
        gaussian = GaussianNoise(self.config)
        poisson = PoissonNoise(self.config)
        speckle = SpeckleNoise(self.config)

        # Apply each noise type
        noisy_g = gaussian.add_noise(clean_image, sigma=gaussian_sigma)
        noisy_p = poisson.add_noise(clean_image, scale=poisson_scale)
        noisy_s = speckle.add_noise(clean_image, sigma=speckle_sigma)

        # Weighted combination
        w_g, w_p, w_s = weights
        total_w = w_g + w_p + w_s
        noisy = (w_g * noisy_g + w_p * noisy_p + w_s * noisy_s) / total_w

        # Clip
        if clean_image.max() <= 1.0:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            noisy = np.clip(noisy, 0, 255).astype(clean_image.dtype)

        return noisy


def get_noise_model(name: str, seed: int = 42) -> BaseNoiseModel:
    """
    Factory function to get noise model by name.

    Args:
        name: 'gaussian', 'poisson', 'speckle', 'rician', 'mixed'
        seed: Random seed

    Returns:
        Noise model instance
    """
    config = NoiseConfig(seed=seed)

    models = {
        "gaussian": GaussianNoise,
        "poisson": PoissonNoise,
        "speckle": SpeckleNoise,
        "rician": RicianNoise,
        "mixed": MixedNoise,
    }

    if name.lower() not in models:
        raise ValueError(f"Unknown noise model: {name}. Available: {list(models.keys())}")

    return models[name.lower()](config)


# Evaluation noise configurations (per requirements)
EVAL_NOISE_CONFIGS = [
    {"name": "gaussian", "params": {"sigma": 15}, "label": "Gaussian (σ=15)"},
    {"name": "gaussian", "params": {"sigma": 25}, "label": "Gaussian (σ=25)"},
    {"name": "poisson", "params": {"scale": 1.0}, "label": "Poisson"},
    {"name": "speckle", "params": {"sigma": 0.1}, "label": "Speckle"},
]

# All noise types for comparison table
ALL_NOISE_CONFIGS = [
    {"name": "gaussian", "params": {"sigma": 15}, "label": "Gaussian (σ=15)"},
    {"name": "gaussian", "params": {"sigma": 25}, "label": "Gaussian (σ=25)"},
    {"name": "poisson", "params": {"scale": 1.0}, "label": "Poisson"},
    {"name": "speckle", "params": {"sigma": 0.1}, "label": "Speckle"},
    {"name": "rician", "params": {"sigma": 10}, "label": "Rician (σ=10)"},
    {"name": "mixed", "params": {"gaussian_sigma": 10, "poisson_scale": 1.0, "speckle_sigma": 0.05}, "label": "Mixed"},
]