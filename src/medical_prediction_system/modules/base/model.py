"""
Base Classifier Model with Transfer Learning.

Supports various backbones (DenseNet, ResNet, EfficientNet, ConvNeXt, etc.)
via timm. Includes Grad-CAM support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass
import timm


@dataclass
class ModelConfig:
    """Configuration for classifier model."""
    backbone: str = "densenet121"
    pretrained: bool = True
    num_classes: int = 14
    in_channels: int = 3
    dropout: float = 0.3
    hidden_dim: int = 512
    pool: str = "avg"  # avg, max, gem
    freeze_backbone: bool = False
    freeze_epochs: int = 0
    task_type: str = "multilabel"  # multilabel, multiclass, binary
    use_gradcam: bool = True


class BaseClassifier(nn.Module):
    """
    Base classifier with transfer learning backbone.

    Features:
    - Multiple backbone support via timm
    - Flexible pooling (avg, max, GeM)
    - Dropout and hidden layer
    - Grad-CAM support
    - Freeze/unfreeze backbone
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.backbone = None
        self.head = None
        self.gradients = None
        self.activations = None

        self._build_model()
        self._setup_gradcam()

    def _build_model(self):
        """Build the model architecture."""
        # Create backbone
        self.backbone = timm.create_model(
            self.config.backbone,
            pretrained=self.config.pretrained,
            in_chans=self.config.in_channels,
            num_classes=0,  # Remove classifier head
            global_pool="",  # No pooling, we'll do it manually
        )

        # Get feature dimension
        with torch.no_grad():
            dummy = torch.zeros(1, self.config.in_channels, 224, 224)
            features = self.backbone(dummy)
            if isinstance(features, (list, tuple)):
                features = features[-1]
            if features.ndim == 4:
                # Spatial features - apply pooling
                self.feature_dim = features.shape[1]
            else:
                self.feature_dim = features.shape[1]

        # Pooling
        if self.config.pool == "gem":
            self.pool = GeneralizedMeanPooling()
        elif self.config.pool == "max":
            self.pool = nn.AdaptiveMaxPool2d(1)
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)

        # Head
        self.head = nn.Sequential(
            nn.Dropout(self.config.dropout),
            nn.Linear(self.feature_dim, self.config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim, self.config.num_classes),
        )

        # Initialize head
        self._init_head()

    def _init_head(self):
        """Initialize head weights."""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _setup_gradcam(self):
        """Setup hooks for Grad-CAM."""
        if not self.config.use_gradcam:
            return

        # Find target layer (last conv layer)
        self.target_layer = self._find_target_layer()
        if self.target_layer:
            self.target_layer.register_forward_hook(self._save_activation)
            self.target_layer.register_full_backward_hook(self._save_gradient)

    def _find_target_layer(self) -> Optional[nn.Module]:
        """Find the last convolutional layer in the backbone."""
        # Common layer names for different backbones
        target_names = [
            "features", "layer4", "stages", "blocks", "conv_head",
            "features.denseblock4", "layer4", "stages.3", "blocks.3",
        ]

        for name, module in self.backbone.named_modules():
            if any(t in name for t in target_names):
                if isinstance(module, (nn.Conv2d, nn.Sequential)):
                    # Return the last conv in sequence
                    convs = [m for m in module.modules() if isinstance(m, nn.Conv2d)]
                    if convs:
                        return convs[-1]

        # Fallback: return last conv2d
        convs = [m for m in self.backbone.modules() if isinstance(m, nn.Conv2d)]
        return convs[-1] if convs else None

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def get_activations_gradient(self) -> Optional[torch.Tensor]:
        return self.gradients

    def get_activations(self) -> Optional[torch.Tensor]:
        return self.activations

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Backbone features
        features = self.backbone(x)

        # Handle multi-stage outputs
        if isinstance(features, (list, tuple)):
            features = features[-1]

        # Pool if spatial
        if features.ndim == 4:
            features = self.pool(features)
            features = torch.flatten(features, 1)

        # Head
        logits = self.head(features)

        # Apply activation based on task type
        if self.config.task_type == "multilabel":
            return torch.sigmoid(logits)
        elif self.config.task_type == "binary":
            return torch.sigmoid(logits)
        else:
            return logits  # Raw logits for CrossEntropy

    def freeze_backbone(self, freeze: bool = True):
        """Freeze or unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def unfreeze_after_epoch(self, epoch: int):
        """Unfreeze backbone after specified epoch."""
        if epoch >= self.config.freeze_epochs and self.config.freeze_backbone:
            self.freeze_backbone(False)
            self.config.freeze_backbone = False

    def get_gradcam(self, class_idx: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Generate Grad-CAM heatmap.

        Args:
            class_idx: Target class index (None = max activation)

        Returns:
            Heatmap as numpy array (H, W) in [0, 1]
        """
        if self.gradients is None or self.activations is None:
            return None

        # Get gradients and activations
        gradients = self.gradients  # (B, C, H, W)
        activations = self.activations  # (B, C, H, W)

        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (B, C, 1, 1)

        # Weighted combination
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (B, 1, H, W)
        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.squeeze().cpu().numpy()


class GeneralizedMeanPooling(nn.Module):
    """Generalized Mean Pooling (GeM)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1. / self.p)


def create_classifier(config: ModelConfig) -> BaseClassifier:
    """Factory function to create classifier."""
    return BaseClassifier(config)


# Common backbone configurations
BACKBONE_CONFIGS = {
    "densenet121": {"feature_dim": 1024, "target_layer": "features.denseblock4"},
    "densenet169": {"feature_dim": 1664, "target_layer": "features.denseblock4"},
    "densenet201": {"feature_dim": 1920, "target_layer": "features.denseblock4"},
    "resnet50": {"feature_dim": 2048, "target_layer": "layer4"},
    "resnet101": {"feature_dim": 2048, "target_layer": "layer4"},
    "efficientnet_b0": {"feature_dim": 1280, "target_layer": "features.8"},
    "efficientnet_b3": {"feature_dim": 1536, "target_layer": "features.8"},
    "efficientnet_b4": {"feature_dim": 1792, "target_layer": "features.8"},
    "convnext_tiny": {"feature_dim": 768, "target_layer": "stages.3"},
    "convnext_small": {"feature_dim": 768, "target_layer": "stages.3"},
    "vit_base_patch16_224": {"feature_dim": 768, "target_layer": "blocks.11"},
}