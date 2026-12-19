"""
Synthetic Data Generator for Denoising Training.

Generates noisy/clean image pairs from clean medical images.
Supports multiple noise models with configurable parameters.
"""

import os
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from medical_prediction_system.enhancement.synthetic_data.noise_models import (
    BaseNoiseModel,
    get_noise_model,
    EVAL_NOISE_CONFIGS,
    ALL_NOISE_CONFIGS,
)


@dataclass
class GeneratorConfig:
    """Configuration for synthetic data generation."""
    num_samples: int = 10000
    clean_source_dir: str = "data/raw/chest_xray"
    output_dir: str = "data/synthetic"
    image_size: Tuple[int, int] = (224, 224)
    split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    noise_configs: List[Dict[str, Any]] = field(default_factory=lambda: ALL_NOISE_CONFIGS)
    output_format: str = "png"
    seed: int = 42
    augment_clean: bool = True


class SyntheticDataGenerator:
    """
    Generate synthetic noisy/clean image pairs for denoising training.

    Pipeline:
    1. Load clean images from source directory
    2. Apply augmentations (optional)
    3. Apply selected noise models
    4. Save paired images (noisy, clean)
    5. Create train/val/test splits
    """

    def __init__(self, config: Optional[GeneratorConfig] = None):
        self.config = config or GeneratorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self._noise_models = {}

    def _get_noise_model(self, name: str) -> BaseNoiseModel:
        """Get or create noise model instance."""
        if name not in self._noise_models:
            self._noise_models[name] = get_noise_model(name, self.config.seed)
        return self._noise_models[name]

    def _load_clean_images(self, source_dir: str) -> List[np.ndarray]:
        """Load clean images from directory."""
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        # Find all image files
        extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm"}
        image_files = []
        for ext in extensions:
            image_files.extend(source_path.rglob(f"*{ext}"))
            image_files.extend(source_path.rglob(f"*{ext.upper()}"))

        if not image_files:
            raise ValueError(f"No images found in {source_dir}")

        images = []
        for img_path in tqdm(image_files, desc="Loading clean images"):
            try:
                if img_path.suffix.lower() == ".dcm":
                    import pydicom
                    ds = pydicom.dcmread(str(img_path))
                    img = ds.pixel_array
                    # Normalize DICOM
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                else:
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue

                # Resize to target size
                img = cv2.resize(img, self.config.image_size, interpolation=cv2.INTER_AREA)
                images.append(img)
            except Exception as e:
                print(f"Warning: Failed to load {img_path}: {e}")

        return images

    def _augment_clean(self, image: np.ndarray) -> np.ndarray:
        """Apply augmentation to clean image."""
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.GaussNoise(var_limit=(5, 15), p=0.2),
            A.ElasticTransform(alpha=1, sigma=20, p=0.2, border_mode=cv2.BORDER_REFLECT_101),
        ])
        return transform(image=image)["image"]

    def generate_pairs(
        self,
        clean_images: List[np.ndarray],
        noise_configs: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray, str]]:
        """
        Generate noisy/clean pairs.

        Returns:
            List of (noisy_image, clean_image, noise_label) tuples
        """
        if noise_configs is None:
            noise_configs = self.config.noise_configs

        pairs = []
        n_per_noise = max(1, self.config.num_samples // len(noise_configs))

        for noise_cfg in noise_configs:
            noise_name = noise_cfg["name"]
            noise_params = noise_cfg["params"]
            noise_label = noise_cfg.get("label", noise_name)

            model = self._get_noise_model(noise_name)

            for i in range(n_per_noise):
                # Randomly select clean image
                clean_idx = self.rng.integers(0, len(clean_images))
                clean = clean_images[clean_idx].copy().astype(np.float32)

                # Normalize to 0-1 for noise models
                if clean.max() > 1.0:
                    clean = clean / 255.0

                # Augment clean image
                if self.config.augment_clean:
                    clean = self._augment_clean(clean)

                # Add noise
                noisy = model.add_noise(clean, **noise_params)

                # Convert back to uint8
                clean_uint8 = (clean * 255).astype(np.uint8)
                noisy_uint8 = (noisy * 255).astype(np.uint8)

                pairs.append((noisy_uint8, clean_uint8, noise_label))

        # Shuffle
        self.rng.shuffle(pairs)
        return pairs[:self.config.num_samples]

    def save_pairs(
        self,
        pairs: List[Tuple[np.ndarray, np.ndarray, str]],
        output_dir: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """
        Save pairs to disk with train/val/test split.

        Returns:
            Dictionary with split names and file lists
        """
        if output_dir is None:
            output_dir = self.config.output_dir

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create split directories
        splits = ["train", "val", "test"]
        for split in splits:
            (output_path / split / "noisy").mkdir(parents=True, exist_ok=True)
            (output_path / split / "clean").mkdir(parents=True, exist_ok=True)

        # Assign splits
        n_total = len(pairs)
        n_train = int(n_total * self.config.split_ratio[0])
        n_val = int(n_total * self.config.split_ratio[1])

        split_indices = {
            "train": range(0, n_train),
            "val": range(n_train, n_train + n_val),
            "test": range(n_train + n_val, n_total),
        }

        saved_files = {split: [] for split in splits}

        for split_name, indices in split_indices.items():
            split_dir = output_path / split_name
            for idx in tqdm(indices, desc=f"Saving {split_name}"):
                noisy, clean, noise_label = pairs[idx]

                # Filename with noise type info
                filename = f"{split_name}_{idx:06d}_{noise_label.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '').replace('σ', 'sigma')}.{self.config.output_format}"

                cv2.imwrite(str(split_dir / "noisy" / filename), noisy)
                cv2.imwrite(str(split_dir / "clean" / filename), clean)

                saved_files[split_name].append(filename)

        # Save metadata
        import json
        metadata = {
            "config": {
                "num_samples": self.config.num_samples,
                "image_size": self.config.image_size,
                "split_ratio": self.config.split_ratio,
                "noise_configs": self.config.noise_configs,
                "seed": self.config.seed,
            },
            "splits": saved_files,
        }
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        return saved_files

    def run(
        self,
        source_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """
        Full pipeline: load -> generate -> save.

        Returns:
            Dictionary with split file lists
        """
        if source_dir is None:
            source_dir = self.config.clean_source_dir
        if output_dir is None:
            output_dir = self.config.output_dir

        print(f"Loading clean images from {source_dir}...")
        clean_images = self._load_clean_images(source_dir)
        print(f"Loaded {len(clean_images)} clean images")

        print("Generating noisy/clean pairs...")
        pairs = self.generate_pairs(clean_images)

        print(f"Saving {len(pairs)} pairs to {output_dir}...")
        saved_files = self.save_pairs(pairs, output_dir)

        for split, files in saved_files.items():
            print(f"  {split}: {len(files)} pairs")

        return saved_files


def create_synthetic_dataset(
    source_dir: str,
    output_dir: str,
    num_samples: int = 10000,
    image_size: Tuple[int, int] = (224, 224),
    noise_types: Optional[List[str]] = None,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Convenience function to create synthetic dataset.

    Args:
        source_dir: Directory with clean images
        output_dir: Output directory
        num_samples: Total number of pairs to generate
        image_size: Target image size
        noise_types: List of noise types (None = all)
        seed: Random seed

    Returns:
        Split file lists
    """
    # Filter noise configs
    if noise_types is None:
        noise_configs = ALL_NOISE_CONFIGS
    else:
        noise_configs = [c for c in ALL_NOISE_CONFIGS if c["name"] in noise_types]

    config = GeneratorConfig(
        num_samples=num_samples,
        clean_source_dir=source_dir,
        output_dir=output_dir,
        image_size=image_size,
        noise_configs=noise_configs,
        seed=seed,
    )

    generator = SyntheticDataGenerator(config)
    return generator.run()