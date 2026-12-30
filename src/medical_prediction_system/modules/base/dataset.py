"""
Base Medical Dataset Class.

Handles patient-level splits, class imbalance, and augmentation.
Supports both image and signal (ECG) data.
"""

import os
import platform
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any, Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

from medical_prediction_system.common.config import load_config
from medical_prediction_system.common.splits import create_splits, analyze_split, print_split_stats
from medical_prediction_system.common.transforms import get_train_transforms, get_val_transforms
from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, PipelineConfig


@dataclass
class DatasetConfig:
    """Configuration for medical dataset."""
    name: str
    root_dir: str
    csv_file: str
    image_col: str
    label_col: Union[str, List[str]]
    patient_id_col: str
    image_size: Tuple[int, int] = (224, 224)
    task_type: str = "multilabel"  # multilabel, multiclass, binary
    frontal_only: bool = False
    cache_images: bool = False
    normalize: Dict[str, List[float]] = field(default_factory=lambda: {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    })

    # Split config
    split_method: str = "patient"
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    stratify_by: str = "label"
    split_seed: int = 42

    # Imbalance
    imbalance_method: str = "weighted_loss"  # weighted_loss, sampler, focal_loss
    class_weights: Union[str, List[float]] = "auto"

    # Enhancement
    use_enhancement: bool = False
    enhancement_config: Optional[PipelineConfig] = None


class BaseMedicalDataset(Dataset):
    """
    Base dataset for medical imaging.

    Features:
    - Patient-level splits (no leakage)
    - Class imbalance handling (weights, sampler)
    - Optional enhancement pipeline
    - Albumentations augmentations
    - Supports multilabel, multiclass, binary
    """

    def __init__(
        self,
        config: DatasetConfig,
        split: str = "train",
        df: Optional[pd.DataFrame] = None,
        splits: Optional[Dict[str, np.ndarray]] = None,
        transform: Optional[Callable] = None,
    ):
        """
        Args:
            config: Dataset configuration
            split: 'train', 'val', or 'test'
            df: Pre-loaded DataFrame (optional)
            splits: Pre-computed split masks (optional)
            transform: Custom transform (overrides config)
        """
        self.config = config
        self.split = split
        self.transform = transform

        # Load data
        if df is not None:
            self.df = df.copy()
        else:
            csv_path = Path(config.root_dir) / config.csv_file
            self.df = pd.read_csv(csv_path)

        # Compute splits if not provided
        if splits is not None:
            self.splits = splits
        else:
            self.splits = create_splits(
                df=self.df,
                patient_id_col=config.patient_id_col,
                label_col=config.label_col if isinstance(config.label_col, str) else config.label_col[0],
                method=config.split_method,
                ratios=config.split_ratios,
                stratify_by=config.stratify_by,
                seed=config.split_seed,
            )

        # Filter by split
        self.indices = np.where(self.splits[split])[0]
        self.df_split = self.df.iloc[self.indices].reset_index(drop=True)

        # Setup transforms
        if self.transform is None:
            if split == "train":
                self.transform = get_train_transforms(
                    image_size=config.image_size,
                    normalize=config.normalize,
                    aug_config=self._get_aug_config(),
                )
            else:
                self.transform = get_val_transforms(
                    image_size=config.image_size,
                    normalize=config.normalize,
                )

        # Setup enhancement pipeline
        self.enhancement = None
        if config.use_enhancement and config.enhancement_config:
            self.enhancement = EnhancementPipeline(config.enhancement_config)

        # Compute class weights
        self.class_weights = self._compute_class_weights()

        # Cache images if requested
        self.image_cache = {}
        if config.cache_images:
            self._cache_images()

    def _get_aug_config(self) -> Dict:
        """Get augmentation config from child class."""
        return {}

    def _compute_class_weights(self) -> Optional[torch.Tensor]:
        """Compute class weights for imbalance handling."""
        if self.config.imbalance_method == "weighted_loss":
            labels = self._get_labels_array()
            if self.config.task_type == "multilabel":
                # Per-class positive weights
                pos_counts = labels.sum(axis=0)
                neg_counts = len(labels) - pos_counts
                weights = neg_counts / np.maximum(pos_counts, 1)
                return torch.tensor(weights, dtype=torch.float32)
            else:
                # Multiclass/binary
                class_counts = np.bincount(labels.flatten().astype(int))
                total = len(labels)
                weights = total / (len(class_counts) * np.maximum(class_counts, 1))
                return torch.tensor(weights, dtype=torch.float32)
        return None

    def _get_labels_array(self) -> np.ndarray:
        """Get labels as numpy array."""
        if isinstance(self.config.label_col, str):
            return self.df_split[self.config.label_col].values
        else:
            return self.df_split[self.config.label_col].values

    def _cache_images(self):
        """Pre-load images into memory."""
        for idx in range(len(self)):
            _ = self[idx]  # This will populate cache

    def _load_image(self, idx: int) -> np.ndarray:
        """Load image from disk. Override in child class."""
        raise NotImplementedError

    def _get_label(self, idx: int) -> np.ndarray:
        """Get label for index."""
        if isinstance(self.config.label_col, str):
            label = self.df_split.iloc[idx][self.config.label_col]
            if isinstance(label, str):
                # Multi-label string like "A|B|C"
                label = [float(x) for x in label.split("|")]
            return np.array(label, dtype=np.float32)
        else:
            return self.df_split.iloc[idx][self.config.label_col].values.astype(np.float32)

    def _apply_enhancement(self, image: np.ndarray) -> np.ndarray:
        """Apply enhancement pipeline if enabled."""
        if self.enhancement is not None:
            return self.enhancement.enhance(image)
        return image

    def __len__(self) -> int:
        return len(self.df_split)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Check cache
        if idx in self.image_cache:
            image = self.image_cache[idx]
        else:
            image = self._load_image(idx)
            if self.config.cache_images:
                self.image_cache[idx] = image

        # Apply enhancement
        image = self._apply_enhancement(image)

        # Ensure 3 channels for transform
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

        # Get label
        label = self._get_label(idx)
        label = torch.tensor(label, dtype=torch.float32)

        return image, label

    def get_sampler(self) -> Optional[WeightedRandomSampler]:
        """Get weighted sampler for class imbalance."""
        if self.config.imbalance_method != "sampler":
            return None

        labels = self._get_labels_array()
        if self.config.task_type == "multilabel":
            # Use label cardinality for sampling
            label_cardinality = labels.sum(axis=1)
            class_sample_count = np.bincount(label_cardinality.astype(int))
        else:
            class_sample_count = np.bincount(labels.flatten().astype(int))

        weight = 1. / np.maximum(class_sample_count, 1)
        if self.config.task_type == "multilabel":
            samples_weight = weight[label_cardinality.astype(int)]
        else:
            samples_weight = weight[labels.flatten().astype(int)]

        return WeightedRandomSampler(
            samples_weight,
            num_samples=len(samples_weight),
            replacement=True,
        )

    def get_class_weights(self) -> Optional[torch.Tensor]:
        """Get class weights for loss function."""
        return self.class_weights

    def get_split_stats(self) -> Dict:
        """Get split statistics."""
        return analyze_split(self.df, self.splits, self.config.patient_id_col,
                           self.config.label_col if isinstance(self.config.label_col, str) else self.config.label_col[0])

    def print_split_stats(self):
        """Print split statistics."""
        stats = self.get_split_stats()
        print_split_stats(stats)


def create_dataloaders(
    dataset_class,
    config: DatasetConfig,
    batch_size: int = 32,
    val_batch_size: int = 64,
    num_workers: Optional[int] = None,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    # Default num_workers: 0 on Windows (multiprocessing spawn hangs),
    # 4 elsewhere for parallel data loading
    if num_workers is None:
        num_workers = 0 if platform.system() == "Windows" else 4

    # Compute splits once
    df = pd.read_csv(Path(config.root_dir) / config.csv_file)
    splits = create_splits(
        df=df,
        patient_id_col=config.patient_id_col,
        label_col=config.label_col if isinstance(config.label_col, str) else config.label_col[0],
        method=config.split_method,
        ratios=config.split_ratios,
        stratify_by=config.stratify_by,
        seed=config.split_seed,
    )

    # Create datasets
    datasets = {}
    for split in ["train", "val", "test"]:
        datasets[split] = dataset_class(
            config=config,
            split=split,
            df=df,
            splits=splits,
        )

    # Create dataloaders
    dataloaders = {}
    for split in ["train", "val", "test"]:
        sampler = datasets[split].get_sampler() if split == "train" else None
        shuffle = sampler is None and split == "train"

        dataloaders[split] = DataLoader(
            datasets[split],
            batch_size=batch_size if split == "train" else val_batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=split == "train",
        )

    return dataloaders