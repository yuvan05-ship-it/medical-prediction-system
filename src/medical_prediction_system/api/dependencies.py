"""
API Dependencies - Model loading and management.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Any
from functools import lru_cache

import numpy as np
import cv2
import torch
import torch.nn as nn

from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, PipelineConfig
from medical_prediction_system.modules.chest_xray.model import create_chest_xray_classifier
from medical_prediction_system.modules.chest_xray.dataset import create_chest_xray_dataloaders
from medical_prediction_system.explainability.gradcam import GradCAM
from medical_prediction_system.common.config import load_config


# Global model cache
_models: Dict[str, nn.Module] = {}
_enhancement_pipeline: Optional[EnhancementPipeline] = None
_gradcam_instances: Dict[str, GradCAM] = {}


def get_device() -> torch.device:
    """Get the device to use for inference."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_enhancement_pipeline(
    denoising_method: str = "nlm",
    nlm_h: float = 10.0,
    clahe_clip_limit: float = 2.0,
    unsharp_amount: float = 1.5,
) -> EnhancementPipeline:
    """Get or create enhancement pipeline."""
    global _enhancement_pipeline

    config = PipelineConfig(
        denoising_enabled=True,
        denoising_method=denoising_method,
        nlm_h=nlm_h,
        contrast_enabled=True,
        clahe_clip_limit=clahe_clip_limit,
        sharpening_enabled=True,
        unsharp_amount=unsharp_amount,
    )

    # Create new pipeline with these params (could cache based on params)
    return EnhancementPipeline(config)


def load_chest_xray_model(model_path: Optional[str] = None) -> nn.Module:
    """Load chest X-ray model."""
    global _models

    cache_key = f"chest_xray_{model_path or 'default'}"

    if cache_key in _models:
        return _models[cache_key]

    # Create model
    model = create_chest_xray_classifier()

    # Load weights if provided
    if model_path and Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=get_device())
        # Support PyTorch Lightning checkpoints, which nest the state dict
        # under the "state_dict" key and prefix module keys with "model."
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in checkpoint["state_dict"].items()
            }
        else:
            state_dict = checkpoint
        # Drop checkpoint-only keys (e.g. Lightning criterion buffers) so only
        # the classifier's own weights are loaded
        model_keys = model.state_dict().keys()
        state_dict = {k: v for k, v in state_dict.items() if k in model_keys}
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded chest X-ray model from {model_path}")
    else:
        print("Using untrained chest X-ray model (random weights)")

    model.to(get_device())
    model.eval()

    _models[cache_key] = model
    return model


def get_chest_xray_model(model_path: Optional[str] = None) -> nn.Module:
    """Dependency to get chest X-ray model."""
    return load_chest_xray_model(model_path)


def get_gradcam(model: nn.Module, module_name: str) -> GradCAM:
    """Get or create Grad-CAM instance for model."""
    global _gradcam_instances

    if module_name not in _gradcam_instances:
        _gradcam_instances[module_name] = GradCAM(model)

    return _gradcam_instances[module_name]


def get_model_path(module: str) -> Optional[str]:
    """Get model path for module.

    Searches recursively through subfolders so checkpoints saved in
    models/chest_xray/densenet121/ (or any nested directory) are found.
    """
    model_dir = Path("models") / module
    if model_dir.exists():
        checkpoints = list(model_dir.rglob("*.ckpt")) + list(model_dir.rglob("*.pth"))
        if checkpoints:
            # Sort by modification time, return latest
            return str(sorted(checkpoints, key=lambda x: x.stat().st_mtime)[-1])
    return None


def preprocess_image_base64(image_base64: str, target_size: tuple = (224, 224)) -> torch.Tensor:
    """
    Preprocess base64 image to model input tensor.

    Args:
        image_base64: Base64 encoded image
        target_size: Target (H, W)

    Returns:
        Tensor of shape (1, C, H, W) normalized for model
    """
    import base64
    import io
    from PIL import Image
    import numpy as np
    import cv2

    # Decode base64
    image_data = base64.b64decode(image_base64)
    image = Image.open(io.BytesIO(image_data))

    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Convert to numpy
    img_array = np.array(image)

    # Resize
    img_array = cv2.resize(img_array, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)

    # Normalize (ImageNet stats)
    img_array = img_array.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_array = (img_array - mean) / std

    # Convert to tensor (C, H, W)
    img_tensor = torch.from_numpy(img_array.transpose(2, 0, 1)).float().unsqueeze(0)

    return img_tensor


def tensor_to_base64(tensor: torch.Tensor) -> str:
    """Convert tensor to base64 encoded PNG."""
    import base64
    import io
    from PIL import Image
    import numpy as np

    # Denormalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    img = tensor.squeeze(0).cpu() * std + mean
    img = torch.clamp(img, 0, 1)
    img = (img * 255).byte().permute(1, 2, 0).numpy()

    # Convert to PIL and encode
    pil_img = Image.fromarray(img)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def numpy_to_base64(img_array: np.ndarray) -> str:
    """Convert numpy array to base64 encoded PNG."""
    import base64
    import io
    from PIL import Image

    if img_array.dtype != np.uint8:
        if img_array.max() <= 1.0:
            img_array = (img_array * 255).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

    # Handle grayscale
    if img_array.ndim == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

    pil_img = Image.fromarray(img_array)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_to_base64(img_array: np.ndarray) -> str:
    """Convert image array (numpy or PIL) to base64 encoded PNG.

    Alias for numpy_to_base64 for compatibility.
    """
    return numpy_to_base64(img_array)


def create_heatmap_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Create heatmap overlay on image."""
    import cv2

    # Ensure heatmap is 0-255
    if heatmap.max() <= 1.0:
        heatmap = (heatmap * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)

    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Ensure image is 3-channel
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Resize heatmap to match image
    if heatmap_colored.shape[:2] != image.shape[:2]:
        heatmap_colored = cv2.resize(heatmap_colored, (image.shape[1], image.shape[0]))

    # Overlay
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlay