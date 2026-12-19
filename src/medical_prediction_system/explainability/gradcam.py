"""
Grad-CAM and Grad-CAM++ Implementation.

Reference: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
Selvaraju et al., ICCV 2017

Grad-CAM++: "Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks"
Chattopadhyay et al., WACV 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional, List, Tuple, Dict, Any
from contextlib import contextmanager


class GradCAM:
    """
    Grad-CAM for visualizing model decisions.

    Computes gradient-weighted class activation mapping.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        use_relu: bool = True,
    ):
        """
        Args:
            model: PyTorch model with backbone and head
            target_layer: Target convolutional layer (auto-detect if None)
            use_relu: Apply ReLU to Grad-CAM output
        """
        self.model = model
        self.use_relu = use_relu
        self.device = next(model.parameters()).device

        # Find target layer
        self.target_layer = target_layer or self._find_target_layer()
        if self.target_layer is None:
            raise ValueError("Could not find target layer for Grad-CAM")

        # Hooks
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _find_target_layer(self) -> Optional[nn.Module]:
        """Auto-detect the last convolutional layer."""
        # Common layer names/patterns
        candidates = []

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                candidates.append((name, module))

        if not candidates:
            return None

        # Return the last conv layer
        return candidates[-1][1]

    def _register_hooks(self):
        """Register forward and backward hooks."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.forward_handle = self.target_layer.register_forward_hook(forward_hook)
        self.backward_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        """Remove hooks."""
        if hasattr(self, 'forward_handle'):
            self.forward_handle.remove()
        if hasattr(self, 'backward_handle'):
            self.backward_handle.remove()

    def __del__(self):
        self.remove_hooks()

    @contextmanager
    def _hook_context(self):
        """Context manager for hooks."""
        try:
            yield
        finally:
            self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        target_layer: Optional[nn.Module] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input tensor (1, C, H, W)
            target_class: Target class index (None = max prediction)
            target_layer: Override target layer

        Returns:
            Heatmap as numpy array (H, W) in [0, 1]
        """
        self.model.eval()

        # Temporarily replace target layer if provided
        original_layer = self.target_layer
        if target_layer is not None:
            self.target_layer = target_layer
            self.remove_hooks()
            self._register_hooks()

        try:
            # Forward pass
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)

            output = self.model(input_tensor)

            # Handle different output shapes
            if output.dim() == 1:
                output = output.unsqueeze(0)

            # Determine target class
            if target_class is None:
                target_class = output.argmax(dim=1).item()

            # Zero gradients
            self.model.zero_grad()

            # Backward pass for target class
            target_score = output[0, target_class]
            target_score.backward(retain_graph=True)

            # Get gradients and activations
            gradients = self.gradients  # (1, C, H, W)
            activations = self.activations  # (1, C, H, W)

            if gradients is None or activations is None:
                raise RuntimeError("Gradients or activations not captured. Check hooks.")

            # Global average pooling of gradients
            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

            # Weighted combination
            cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H, W)

            if self.use_relu:
                cam = F.relu(cam)

            # Normalize to [0, 1]
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)

            # Resize to input size
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

            return cam.squeeze().cpu().numpy()

        finally:
            # Restore original layer
            if target_layer is not None:
                self.target_layer = original_layer
                self.remove_hooks()
                self._register_hooks()

    def generate_batch(
        self,
        input_tensor: torch.Tensor,
        target_classes: Optional[List[int]] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM for batch.

        Args:
            input_tensor: Input tensor (B, C, H, W)
            target_classes: List of target class indices (None = max per sample)

        Returns:
            Heatmaps as numpy array (B, H, W) in [0, 1]
        """
        heatmaps = []
        for i in range(input_tensor.shape[0]):
            single_input = input_tensor[i:i+1]
            target = target_classes[i] if target_classes else None
            hm = self.generate(single_input, target)
            heatmaps.append(hm)
        return np.stack(heatmaps)


class GradCAMpp(GradCAM):
    """
    Grad-CAM++ with improved gradient weighting.

    Uses second-order gradients for better localization.
    """

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        target_layer: Optional[nn.Module] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM++ heatmap."""
        self.model.eval()

        original_layer = self.target_layer
        if target_layer is not None:
            self.target_layer = target_layer
            self.remove_hooks()
            self._register_hooks()

        try:
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)

            output = self.model(input_tensor)

            if output.dim() == 1:
                output = output.unsqueeze(0)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            self.model.zero_grad()

            target_score = output[0, target_class]
            target_score.backward(retain_graph=True)

            gradients = self.gradients
            activations = self.activations

            if gradients is None or activations is None:
                raise RuntimeError("Gradients or activations not captured.")

            # Grad-CAM++ weighting: α_k^c = sum(grad^2) / (2*sum(grad^2) + sum(grad^3 * A))
            # Where A is activations

            # First order gradients
            grad_pow2 = gradients ** 2
            grad_pow3 = gradients ** 3

            # Global sum of activations
            sum_activations = torch.sum(activations, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

            # Avoid division by zero
            eps = 1e-8
            alpha_num = grad_pow2
            alpha_denom = 2 * grad_pow2 + grad_pow3 * sum_activations + eps
            alpha = alpha_num / alpha_denom  # (1, C, H, W)

            # ReLU on alpha
            alpha = F.relu(alpha)

            # Weighted combination
            weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

            cam = torch.sum(weights * activations, dim=1, keepdim=True)

            cam = F.relu(cam)

            # Normalize
            cam = cam - cam.min()
            cam = cam / (cam.max() + eps)

            # Resize
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

            return cam.squeeze().cpu().numpy()

        finally:
            if target_layer is not None:
                self.target_layer = original_layer
                self.remove_hooks()
                self._register_hooks()


class MultiLayerGradCAM:
    """
    Grad-CAM from multiple layers combined.

    Combines Grad-CAM from different depths for better coverage.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: List[nn.Module],
        weights: Optional[List[float]] = None,
    ):
        """
        Args:
            model: PyTorch model
            target_layers: List of target layers
            weights: Weights for each layer (default: equal)
        """
        self.model = model
        self.target_layers = target_layers
        self.weights = weights or [1.0 / len(target_layers)] * len(target_layers)

        self.gradcam_instances = [
            GradCAM(model, layer) for layer in target_layers
        ]

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Generate combined Grad-CAM from multiple layers."""
        heatmaps = []

        for i, gradcam in enumerate(self.gradcam_instances):
            hm = gradcam.generate(input_tensor, target_class)
            heatmaps.append(hm * self.weights[i])

        # Combine
        combined = np.sum(heatmaps, axis=0)

        # Normalize
        combined = combined - combined.min()
        combined = combined / (combined.max() + 1e-8)

        return combined

    def remove_hooks(self):
        """Remove all hooks."""
        for gc in self.gradcam_instances:
            gc.remove_hooks()


def create_gradcam_for_model(
    model: nn.Module,
    method: str = "gradcam",
    target_layer: Optional[nn.Module] = None,
) -> GradCAM:
    """
    Factory function to create Grad-CAM variant.

    Args:
        model: PyTorch model
        method: 'gradcam', 'gradcam++', or 'multilayer'
        target_layer: Target layer (auto-detect if None)

    Returns:
        Grad-CAM instance
    """
    if method == "gradcam":
        return GradCAM(model, target_layer)
    elif method == "gradcam++":
        return GradCAMpp(model, target_layer)
    elif method == "multilayer":
        # Auto-detect multiple layers
        layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                layers.append(module)
        # Use last 3 conv layers
        return MultiLayerGradCAM(model, layers[-3:])
    else:
        raise ValueError(f"Unknown method: {method}")


def get_gradcam_target_layer(model: nn.Module, backbone_name: str) -> Optional[nn.Module]:
    """
    Get appropriate target layer for known backbones.

    Args:
        model: Model with backbone attribute
        backbone_name: Name of backbone

    Returns:
        Target layer or None
    """
    backbone = getattr(model, 'backbone', model)

    layer_map = {
        "densenet121": "features.denseblock4",
        "densenet169": "features.denseblock4",
        "densenet201": "features.denseblock4",
        "resnet50": "layer4",
        "resnet101": "layer4",
        "efficientnet_b0": "features.8",
        "efficientnet_b3": "features.8",
        "convnext_tiny": "stages.3",
        "vit_base_patch16_224": "blocks.11",
    }

    target_name = layer_map.get(backbone_name.lower())
    if target_name is None:
        return None

    for name, module in backbone.named_modules():
        if name == target_name:
            # Return last conv in the module
            convs = [m for m in module.modules() if isinstance(m, nn.Conv2d)]
            return convs[-1] if convs else module

    return None