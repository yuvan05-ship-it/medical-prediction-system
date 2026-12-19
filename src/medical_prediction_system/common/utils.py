"""
Common utilities: seeding, device management, parameter counting, etc.
"""

import os
import random
import numpy as np
import torch
import cv2
from typing import Optional, Tuple, Union, Any
from pathlib import Path
import hashlib
import json
import yaml


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed
        deterministic: Whether to use deterministic algorithms (slower)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def get_device(device: str = "auto") -> torch.device:
    """
    Get torch device.

    Args:
        device: 'auto', 'cuda', 'cpu', 'mps', or specific device like 'cuda:0'

    Returns:
        torch.device
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """
    Count model parameters.

    Args:
        model: PyTorch model
        trainable_only: Count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_parameter_count(count: int) -> str:
    """Format parameter count with units (K, M, B)."""
    if count >= 1e9:
        return f"{count / 1e9:.2f}B"
    elif count >= 1e6:
        return f"{count / 1e6:.2f}M"
    elif count >= 1e3:
        return f"{count / 1e3:.2f}K"
    return str(count)


def get_model_size(model: torch.nn.Module) -> Tuple[int, str]:
    """Get model size in MB."""
    param_count = count_parameters(model)
    size_mb = param_count * 4 / (1024 ** 2)  # Assuming fp32
    return param_count, f"{size_mb:.2f} MB"


def save_checkpoint(
    state: dict,
    filepath: Union[str, Path],
    is_best: bool = False,
) -> None:
    """
    Save model checkpoint.

    Args:
        state: Dictionary with model state, optimizer, epoch, etc.
        filepath: Path to save checkpoint
        is_best: Whether this is the best model
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    torch.save(state, filepath)

    if is_best:
        best_path = filepath.parent / "best_model.pth"
        torch.save(state, best_path)


def load_checkpoint(
    filepath: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Load model checkpoint.

    Args:
        filepath: Path to checkpoint
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to map tensors to

    Returns:
        Checkpoint dictionary
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint


def compute_hash(filepath: Union[str, Path], algorithm: str = "sha256") -> str:
    """Compute file hash for integrity verification."""
    hash_func = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(filepath: Union[str, Path]) -> dict:
    """Load JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def save_json(data: dict, filepath: Union[str, Path], indent: int = 2) -> None:
    """Save JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=indent, default=str)


def load_yaml(filepath: Union[str, Path]) -> dict:
    """Load YAML file."""
    with open(filepath, "r") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, filepath: Union[str, Path]) -> None:
    """Save YAML file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        yaml.dump(data, f, default_flow_style=False)


class AverageMeter:
    """Track average and current values."""

    def __init__(self, name: str = "", fmt: str = ":.4f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name} {self.val:{self.fmt}} ({self.avg:{self.fmt}})"


class ProgressMeter:
    """Display progress with multiple meters."""

    def __init__(self, num_batches: int, meters: list, prefix: str = ""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch: int):
        entries = [f"{self.prefix}{self.batch_fmtstr.format(batch)}"]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    def _get_batch_fmtstr(self, num_batches: int) -> str:
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to numpy array."""
    return tensor.detach().cpu().numpy()


def numpy_to_tensor(array: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
    """Convert numpy array to tensor."""
    tensor = torch.from_numpy(array)
    if device:
        tensor = tensor.to(device)
    return tensor


def denormalize_image(
    image: Union[np.ndarray, torch.Tensor],
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Denormalize image for visualization."""
    if isinstance(image, torch.Tensor):
        image = tensor_to_numpy(image)

    # Handle (C, H, W) or (H, W, C)
    if image.ndim == 3 and image.shape[0] in [1, 3]:
        image = np.transpose(image, (1, 2, 0))

    mean = np.array(mean).reshape(1, 1, -1)
    std = np.array(std).reshape(1, 1, -1)

    image = image * std + mean
    image = np.clip(image, 0, 1)
    return (image * 255).astype(np.uint8)


def apply_colormap(
    heatmap: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.5,
    image: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply colormap to heatmap and optionally overlay on image.

    Args:
        heatmap: 2D array in [0, 1] or [0, 255]
        colormap: OpenCV colormap
        alpha: Overlay transparency
        image: Optional base image (H, W, 3) in [0, 255]

    Returns:
        Colored heatmap or overlay
    """
    import cv2

    if heatmap.max() <= 1.0:
        heatmap = (heatmap * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)

    colored = cv2.applyColorMap(heatmap, colormap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    if image is not None:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        overlay = cv2.addWeighted(image, 1 - alpha, colored, alpha, 0)
        return overlay

    return colored


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer."""
    return optimizer.param_groups[0]["lr"]


def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set learning rate for all param groups."""
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def freeze_model(model: torch.nn.Module, freeze: bool = True) -> None:
    """Freeze or unfreeze model parameters."""
    for param in model.parameters():
        param.requires_grad = not freeze


def unfreeze_layers(model: torch.nn.Module, layer_names: list) -> None:
    """Unfreeze specific layers by name."""
    for name, param in model.named_parameters():
        if any(layer_name in name for layer_name in layer_names):
            param.requires_grad = True


def get_optimizer_params(model: torch.nn.Module, base_lr: float, head_lr_mult: float = 10.0) -> list:
    """
    Get optimizer parameter groups with different learning rates
    for backbone and head.
    """
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name or "classifier" in name or "fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return [
        {"params": backbone_params, "lr": base_lr},
        {"params": head_params, "lr": base_lr * head_lr_mult},
    ]


# Import cv2 at the bottom to avoid issues if not installed
try:
    import cv2
except ImportError:
    cv2 = None