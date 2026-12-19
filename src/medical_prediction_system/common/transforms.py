"""
Data augmentation transforms using Albumentations.
Supports 2D images (X-ray, retinopathy, kidney) and 1D signals (ECG).
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


# =============================================================================
# 2D Image Transforms (X-ray, Retinopathy, Kidney)
# =============================================================================

def get_train_transforms(
    image_size: Tuple[int, int] = (224, 224),
    normalize: Optional[Dict[str, List[float]]] = None,
    aug_config: Optional[Dict[str, Any]] = None,
) -> A.Compose:
    """
    Get training transforms for 2D medical images.

    Args:
        image_size: Target (height, width)
        normalize: Dict with 'mean' and 'std' keys
        aug_config: Augmentation configuration dict

    Returns:
        Albumentations Compose pipeline
    """
    if normalize is None:
        normalize = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

    if aug_config is None:
        aug_config = {}

    transforms = []

    # Resize
    transforms.append(A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_AREA))

    # Geometric transforms
    if aug_config.get("horizontal_flip", 0) > 0:
        transforms.append(A.HorizontalFlip(p=aug_config["horizontal_flip"]))

    if aug_config.get("vertical_flip", 0) > 0:
        transforms.append(A.VerticalFlip(p=aug_config["vertical_flip"]))

    if aug_config.get("rotate_limit", 0) > 0:
        transforms.append(A.Rotate(
            limit=aug_config["rotate_limit"],
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.5,
        ))

    if "shift_scale_rotate" in aug_config:
        ssr = aug_config["shift_scale_rotate"]
        transforms.append(A.ShiftScaleRotate(
            shift_limit=ssr.get("shift_limit", 0.0625),
            scale_limit=ssr.get("scale_limit", 0.1),
            rotate_limit=ssr.get("rotate_limit", 15),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=ssr.get("p", 0.5),
        ))

    # Photometric transforms
    if "brightness_contrast" in aug_config:
        bc = aug_config["brightness_contrast"]
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=bc.get("brightness_limit", 0.2),
            contrast_limit=bc.get("contrast_limit", 0.2),
            p=bc.get("p", 0.5),
        ))

    if "gaussian_noise" in aug_config:
        gn = aug_config["gaussian_noise"]
        transforms.append(A.GaussNoise(
            var_limit=gn.get("var_limit", [10, 50]),
            p=gn.get("p", 0.3),
        ))

    if "clahe" in aug_config:
        cl = aug_config["clahe"]
        transforms.append(A.CLAHE(
            clip_limit=cl.get("clip_limit", 2.0),
            tile_grid_size=cl.get("tile_grid_size", [8, 8]),
            p=cl.get("p", 0.3),
        ))

    # Elastic/non-rigid transforms
    if "elastic_transform" in aug_config:
        et = aug_config["elastic_transform"]
        transforms.append(A.ElasticTransform(
            alpha=et.get("alpha", 1),
            sigma=et.get("sigma", 50),
            alpha_affine=et.get("alpha_affine", 10),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=et.get("p", 0.2),
        ))

    if "grid_distortion" in aug_config:
        gd = aug_config["grid_distortion"]
        transforms.append(A.GridDistortion(
            num_steps=gd.get("num_steps", 5),
            distort_limit=gd.get("distort_limit", 0.3),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=gd.get("p", 0.2),
        ))

    if "optical_distortion" in aug_config:
        od = aug_config["optical_distortion"]
        transforms.append(A.OpticalDistortion(
            distort_limit=od.get("distort_limit", 0.05),
            shift_limit=od.get("shift_limit", 0.05),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=od.get("p", 0.2),
        ))

    # Dropout/Cutout
    if "coarse_dropout" in aug_config:
        cd = aug_config["coarse_dropout"]
        transforms.append(A.CoarseDropout(
            max_holes=cd.get("max_holes", 8),
            max_height=cd.get("max_height", 32),
            max_width=cd.get("max_width", 32),
            min_holes=cd.get("min_holes", 1),
            min_height=cd.get("min_height", 8),
            min_width=cd.get("min_width", 8),
            fill_value=0,
            p=cd.get("p", 0.3),
        ))

    # Medical imaging specific
    if aug_config.get("speckle_noise", {}).get("p", 0) > 0:
        sn = aug_config["speckle_noise"]
        transforms.append(SpeckleNoise(
            scale_range=sn.get("scale_range", [0.05, 0.15]),
            p=sn.get("p", 0.3),
        ))

    if aug_config.get("motion_blur", {}).get("p", 0) > 0:
        mb = aug_config["motion_blur"]
        transforms.append(A.MotionBlur(
            blur_limit=mb.get("kernel_size", [3, 7]),
            p=mb.get("p", 0.1),
        ))

    # Normalize and ToTensor
    transforms.append(A.Normalize(mean=normalize["mean"], std=normalize["std"]))
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def get_val_transforms(
    image_size: Tuple[int, int] = (224, 224),
    normalize: Optional[Dict[str, List[float]]] = None,
    center_crop: bool = False,
    crop_size: Optional[Tuple[int, int]] = None,
) -> A.Compose:
    """
    Get validation/test transforms for 2D medical images.

    Args:
        image_size: Target (height, width)
        normalize: Dict with 'mean' and 'std' keys
        center_crop: Whether to center crop before resize
        crop_size: Size for center crop (h, w)

    Returns:
        Albumentations Compose pipeline
    """
    if normalize is None:
        normalize = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

    transforms = []

    if center_crop and crop_size:
        transforms.append(A.CenterCrop(crop_size[0], crop_size[1]))

    transforms.append(A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_AREA))
    transforms.append(A.Normalize(mean=normalize["mean"], std=normalize["std"]))
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def get_tta_transforms(
    image_size: Tuple[int, int] = (224, 224),
    normalize: Optional[Dict[str, List[float]]] = None,
    tta_config: Optional[List[str]] = None,
) -> List[A.Compose]:
    """
    Get Test-Time Augmentation (TTA) transforms.

    Args:
        image_size: Target size
        normalize: Normalization parameters
        tta_config: List of TTA transform names

    Returns:
        List of transform pipelines
    """
    if normalize is None:
        normalize = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

    if tta_config is None:
        tta_config = ["original", "horizontal_flip"]

    transforms_list = []

    for tta_name in tta_config:
        t = []

        if tta_name == "original":
            pass
        elif tta_name == "horizontal_flip":
            t.append(A.HorizontalFlip(p=1.0))
        elif tta_name == "vertical_flip":
            t.append(A.VerticalFlip(p=1.0))
        elif tta_name.startswith("rotate_"):
            angle = int(tta_name.split("_")[1])
            t.append(A.Rotate(limit=(angle, angle), p=1.0))
        elif tta_name == "rotate_90":
            t.append(A.Rotate(limit=(90, 90), p=1.0))
        elif tta_name == "rotate_180":
            t.append(A.Rotate(limit=(180, 180), p=1.0))
        elif tta_name == "rotate_270":
            t.append(A.Rotate(limit=(270, 270), p=1.0))
        elif tta_name == "gaussian_noise":
            t.append(A.GaussNoise(var_limit=(10, 20), p=1.0))
        elif tta_name == "brightness_contrast":
            t.append(A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0))
        elif tta_name == "scale_0.9":
            t.append(A.RandomScale(scale_limit=(-0.1, -0.1), p=1.0))
        elif tta_name == "scale_1.1":
            t.append(A.RandomScale(scale_limit=(0.1, 0.1), p=1.0))

        # Common final transforms
        t.extend([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=normalize["mean"], std=normalize["std"]),
            ToTensorV2(),
        ])

        transforms_list.append(A.Compose(t))

    return transforms_list


# =============================================================================
# Custom Transforms
# =============================================================================

class SpeckleNoise(A.ImageOnlyTransform):
    """Simulate ultrasound speckle noise."""

    def __init__(
        self,
        scale_range: Tuple[float, float] = (0.05, 0.15),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.scale_range = scale_range

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        scale = np.random.uniform(*self.scale_range)
        noise = np.random.randn(*img.shape) * scale
        noisy = img * (1 + noise)
        return np.clip(noisy, 0, 255).astype(img.dtype)

    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("scale_range",)


class FundusAugmentation(A.ImageOnlyTransform):
    """Retina-specific augmentations: vessel enhancement, lesion simulation."""

    def __init__(
        self,
        vessel_enhance_prob: float = 0.3,
        lesion_simulate_prob: float = 0.1,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.vessel_enhance_prob = vessel_enhance_prob
        self.lesion_simulate_prob = lesion_simulate_prob

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        if np.random.rand() < self.vessel_enhance_prob:
            # Enhance vessel-like structures using morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            enhanced = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
            img = cv2.addWeighted(img, 1.0, enhanced, 0.3, 0)

        if np.random.rand() < self.lesion_simulate_prob:
            # Simulate microaneurysms/hemorrhages
            h, w = img.shape[:2]
            n_lesions = np.random.randint(1, 5)
            for _ in range(n_lesions):
                cx, cy = np.random.randint(0, w), np.random.randint(0, h)
                radius = np.random.randint(2, 8)
                color = np.random.randint(50, 150)
                cv2.circle(img, (cx, cy), radius, color, -1)

        return img

    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("vessel_enhance_prob", "lesion_simulate_prob")


class RandomCropFromBorder(A.ImageOnlyTransform):
    """Random crop avoiding black borders (common in fundus images)."""

    def __init__(
        self,
        crop_ratio: float = 0.9,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.crop_ratio = crop_ratio

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        ch, cw = int(h * self.crop_ratio), int(w * self.crop_ratio)

        # Find non-black region
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        coords = cv2.findNonZero(thresh)

        if coords is not None:
            x, y, cw_full, ch_full = cv2.boundingRect(coords)
            # Random crop within the content region
            max_x = max(x, x + cw_full - cw)
            max_y = max(y, y + ch_full - ch)
            crop_x = np.random.randint(min(x, max_x), max_x + 1)
            crop_y = np.random.randint(min(y, max_y), max_y + 1)
        else:
            crop_x = np.random.randint(0, w - cw + 1)
            crop_y = np.random.randint(0, h - ch + 1)

        return img[crop_y:crop_y + ch, crop_x:crop_x + cw]

    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("crop_ratio",)


# =============================================================================
# 1D ECG Transforms
# =============================================================================

def get_ecg_train_transforms(
    seq_length: int = 1000,
    n_leads: int = 12,
    aug_config: Optional[Dict[str, Any]] = None,
) -> A.Compose:
    """
    Get training transforms for 1D ECG signals.
    Note: Albumentations primarily for images, so we use custom compose.
    """
    # For ECG, we'll use a custom functional approach
    # This returns a callable that applies 1D augmentations
    return ECGTransforms(seq_length=seq_length, n_leads=n_leads, aug_config=aug_config, is_train=True)


def get_ecg_val_transforms(
    seq_length: int = 1000,
    n_leads: int = 12,
) -> A.Compose:
    """Get validation transforms for ECG (minimal)."""
    return ECGTransforms(seq_length=seq_length, n_leads=n_leads, is_train=False)


class ECGTransforms:
    """ECG-specific 1D augmentations."""

    def __init__(
        self,
        seq_length: int = 1000,
        n_leads: int = 12,
        aug_config: Optional[Dict[str, Any]] = None,
        is_train: bool = True,
    ):
        self.seq_length = seq_length
        self.n_leads = n_leads
        self.aug_config = aug_config or {}
        self.is_train = is_train

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply transforms to ECG signal.

        Args:
            signal: Shape (n_leads, seq_length) or (seq_length, n_leads)

        Returns:
            Transformed signal
        """
        # Ensure (leads, time)
        if signal.shape[0] != self.n_leads and signal.shape[1] == self.n_leads:
            signal = signal.T

        if not self.is_train:
            return self._resize(signal)

        # Apply augmentations
        signal = self._random_crop(signal)
        signal = self._time_warp(signal)
        signal = self._gaussian_noise(signal)
        signal = self._baseline_wander(signal)
        signal = self._powerline_interference(signal)
        signal = self._lead_dropout(signal)
        signal = self._amplitude_scale(signal)
        signal = self._sign_flip(signal)
        signal = self._resize(signal)

        return signal

    def _resize(self, signal: np.ndarray) -> np.ndarray:
        """Resize to target sequence length."""
        current_len = signal.shape[1]
        if current_len == self.seq_length:
            return signal

        # Interpolate
        from scipy import signal as sp_signal
        resampled = sp_signal.resample(signal, self.seq_length, axis=1)
        return resampled.astype(np.float32)

    def _random_crop(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("random_crop", {})
        if np.random.rand() > cfg.get("p", 0.5):
            return signal

        crop_ratio = cfg.get("crop_ratio", 0.9)
        current_len = signal.shape[1]
        crop_len = int(current_len * crop_ratio)
        start = np.random.randint(0, current_len - crop_len + 1)
        return signal[:, start:start + crop_len]

    def _time_warp(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("time_warp", {})
        if np.random.rand() > cfg.get("p", 0.3):
            return signal

        sigma = cfg.get("sigma", 0.2)
        n_knots = 4
        knot_x = np.linspace(0, signal.shape[1] - 1, n_knots)
        knot_y = np.random.normal(1.0, sigma, n_knots)
        from scipy.interpolate import interp1d
        warp_fn = interp1d(knot_x, knot_y, kind='cubic')
        warp_factors = warp_fn(np.arange(signal.shape[1]))
        warp_factors = np.clip(warp_factors, 0.5, 2.0)

        # Apply time warping per lead
        warped = np.zeros_like(signal)
        for i in range(signal.shape[0]):
            warped[i] = np.interp(
                np.arange(signal.shape[1]) * warp_factors,
                np.arange(signal.shape[1]),
                signal[i],
            )
        return warped

    def _gaussian_noise(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("gaussian_noise", {})
        if np.random.rand() > cfg.get("p", 0.3):
            return signal

        std = cfg.get("std", 0.01)
        noise = np.random.normal(0, std, signal.shape)
        return signal + noise.astype(np.float32)

    def _baseline_wander(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("baseline_wander", {})
        if np.random.rand() > cfg.get("p", 0.3):
            return signal

        amplitude = cfg.get("amplitude", 0.1)
        n_cycles = np.random.randint(1, 4)
        t = np.linspace(0, n_cycles * 2 * np.pi, signal.shape[1])
        wander = amplitude * np.sin(t + np.random.rand() * 2 * np.pi)
        return signal + wander.astype(np.float32)

    def _powerline_interference(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("powerline_interference", {})
        if np.random.rand() > cfg.get("p", 0.2):
            return signal

        freq = cfg.get("frequency", 50.0)
        fs = 100  # Assume 100Hz sampling
        t = np.arange(signal.shape[1]) / fs
        interference = 0.1 * np.sin(2 * np.pi * freq * t)
        return signal + interference.astype(np.float32)

    def _lead_dropout(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("lead_dropout", {})
        if np.random.rand() > cfg.get("p", 0.1):
            return signal

        max_leads = cfg.get("max_leads", 2)
        n_drop = np.random.randint(1, max_leads + 1)
        drop_leads = np.random.choice(self.n_leads, n_drop, replace=False)
        signal[drop_leads] = 0
        return signal

    def _amplitude_scale(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("amplitude_scale", {})
        if np.random.rand() > cfg.get("p", 0.3):
            return signal

        scale_range = cfg.get("scale_range", [0.8, 1.2])
        scale = np.random.uniform(*scale_range)
        return signal * scale

    def _sign_flip(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.aug_config.get("sign_flip", {})
        if np.random.rand() > cfg.get("p", 0.1):
            return signal

        flip_leads = np.random.choice(self.n_leads, np.random.randint(1, 3), replace=False)
        signal[flip_leads] = -signal[flip_leads]
        return signal