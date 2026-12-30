"""
Chest X-ray Dataset (CheXpert / ChestX-ray14 / MIMIC-CXR).

Handles multi-label pathology classification with patient-level splits.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import torch
import cv2

from medical_prediction_system.modules.base.dataset import BaseMedicalDataset, DatasetConfig, create_dataloaders
from medical_prediction_system.common.config import load_config, load_module_config


CHEST_XRAY_PATHOLOGIES = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

# Module-level alias for API compatibility (imported by modules/__init__.py)
CHEXPERT_LABELS = CHEST_XRAY_PATHOLOGIES


class ChestXrayDataset(BaseMedicalDataset):
    """
    Chest X-ray Dataset.

    Supports:
    - CheXpert (14 pathologies, multi-label)
    - ChestX-ray14 (14 pathologies, multi-label)
    - MIMIC-CXR (multi-label)

    Features:
    - Frontal view filtering (AP/PA)
    - Patient-level splits
    - Class imbalance handling
    - Optional enhancement pipeline
    """

    CHEXPERT_LABELS = CHEST_XRAY_PATHOLOGIES

    def __init__(
        self,
        config: DatasetConfig,
        split: str = "train",
        df: Optional[pd.DataFrame] = None,
        splits: Optional[Dict[str, np.ndarray]] = None,
        transform: Optional[Any] = None,
    ):
        # Set default label columns if not provided
        if isinstance(config.label_col, str) and config.label_col == "auto":
            config.label_col = self.CHEXPERT_LABELS

        super().__init__(config, split, df, splits, transform)

    def _load_image(self, idx: int) -> np.ndarray:
        """Load chest X-ray image."""
        row = self.df_split.iloc[idx]
        img_path = Path(self.config.root_dir) / row[self.config.image_col]

        # Handle DICOM
        if img_path.suffix.lower() == ".dcm":
            import pydicom
            ds = pydicom.dcmread(str(img_path))
            img = ds.pixel_array
            # Normalize
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Failed to load image: {img_path}")

        return img

    def _get_label(self, idx: int) -> np.ndarray:
        """Get multi-label vector."""
        row = self.df_split.iloc[idx]

        if isinstance(self.config.label_col, list):
            labels = []
            for col in self.config.label_col:
                if col in row:
                    val = row[col]
                    # CheXpert uses -1 for uncertain, 1 for positive, 0 for negative
                    if val == -1:
                        # Uncertain - treat as positive (or could be separate class)
                        labels.append(1.0)
                    else:
                        labels.append(float(max(0, val)))
                else:
                    labels.append(0.0)
            return np.array(labels, dtype=np.float32)
        else:
            # Single label column with pipe-separated values
            return super()._get_label(idx)

    def _get_aug_config(self) -> Dict:
        """Get augmentation config for chest X-ray."""
        return {
            "horizontal_flip": 0.5,
            "rotate_limit": 10,
            "shift_scale_rotate": {
                "shift_limit": 0.05,
                "scale_limit": 0.05,
                "rotate_limit": 10,
                "p": 0.5,
            },
            "brightness_contrast": {
                "brightness_limit": 0.15,
                "contrast_limit": 0.15,
                "p": 0.5,
            },
            "gaussian_noise": {
                "var_limit": [5, 25],
                "p": 0.2,
            },
            "clahe": {
                "clip_limit": 2.0,
                "p": 0.3,
            },
            "grid_distortion": {"p": 0.1},
            "elastic_transform": {
                "alpha": 0.5,
                "sigma": 25,
                "p": 0.1,
            },
        }


def create_chest_xray_dataloaders(
    config_path: str = "configs/chest_xray.yaml",
    batch_size: int = 16,
    val_batch_size: int = 32,
    num_workers: Optional[int] = None,
    pin_memory: bool = True,
    use_enhancement: bool = False,
    enhancement_config: Optional[Any] = None,
) -> Dict[str, torch.utils.data.DataLoader]:
    """
    Create dataloaders for chest X-ray classification.

    Args:
        config_path: Path to chest_xray.yaml config
        batch_size: Training batch size
        val_batch_size: Validation/test batch size
        num_workers: DataLoader workers
        pin_memory: Pin memory for GPU
        use_enhancement: Apply enhancement pipeline
        enhancement_config: Enhancement pipeline config

    Returns:
        Dictionary with train/val/test DataLoaders
    """
    config = load_module_config("chest_xray")

    # Override with enhancement settings
    dataset_config = DatasetConfig(
        name=config.module.name,
        root_dir=config.dataset.root_dir,
        csv_file=config.dataset.csv_file,
        image_col=config.dataset.image_col,
        label_col=config.dataset.label_cols,
        patient_id_col=config.dataset.patient_id_col,
        image_size=tuple(config.dataset.image_size),
        task_type=config.module.task_type,
        frontal_only=config.dataset.frontal_only,
        cache_images=config.dataset.cache_images,
        split_method=config.split.method,
        split_ratios=tuple(config.split.ratios),
        stratify_by=config.split.stratify_by,
        split_seed=config.split.seed,
        imbalance_method=config.imbalance.method,
        class_weights=config.imbalance.class_weights,
        use_enhancement=use_enhancement,
        enhancement_config=enhancement_config,
    )

    return create_dataloaders(
        dataset_class=ChestXrayDataset,
        config=dataset_config,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )