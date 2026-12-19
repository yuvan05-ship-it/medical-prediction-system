"""
DnCNN (Denoising Convolutional Neural Network) for Medical Image Denoising.

Reference: "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising"
Zhang et al., TIP 2017

Architecture: Conv + (Conv + BN + ReLU) x (depth-2) + Conv
Residual learning: predicts noise, output = input - noise
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
from dataclasses import dataclass
from collections import OrderedDict


@dataclass
class DnCNNConfig:
    """Configuration for DnCNN."""
    depth: int = 17              # Total number of layers
    num_channels: int = 64       # Number of feature channels
    kernel_size: int = 3         # Convolution kernel size
    padding: int = 1             # Padding (kernel_size // 2)
    use_bn: bool = True          # Use BatchNorm
    in_channels: int = 1         # Input channels (1 for grayscale, 3 for RGB)
    out_channels: int = 1        # Output channels
    residual_learning: bool = True  # Learn residual (noise) vs direct mapping
    weight_init: str = "kaiming"  # kaiming, orthogonal, xavier


class DnCNN(nn.Module):
    """
    DnCNN for image denoising.

    Key design choices:
    - Residual learning: network predicts noise, cleaner output = input - noise
    - BatchNorm after each conv (except first and last)
    - ReLU activation
    - Symmetric architecture
    """

    def __init__(self, config: Optional[DnCNNConfig] = None):
        super().__init__()
        self.config = config or DnCNNConfig()
        self.depth = self.config.depth
        self.residual_learning = self.config.residual_learning

        self.layers = self._build_network()
        self._initialize_weights()

    def _build_network(self) -> nn.Sequential:
        """Build the DnCNN architecture."""
        layers = OrderedDict()

        # First layer: Conv + ReLU (no BN)
        layers["head_conv"] = nn.Conv2d(
            in_channels=self.config.in_channels,
            out_channels=self.config.num_channels,
            kernel_size=self.config.kernel_size,
            padding=self.config.padding,
            bias=False,
        )
        layers["head_relu"] = nn.ReLU(inplace=True)

        # Middle layers: Conv + BN + ReLU (depth - 2 layers)
        for i in range(self.depth - 2):
            layers[f"body_conv_{i}"] = nn.Conv2d(
                in_channels=self.config.num_channels,
                out_channels=self.config.num_channels,
                kernel_size=self.config.kernel_size,
                padding=self.config.padding,
                bias=False,
            )
            if self.config.use_bn:
                layers[f"body_bn_{i}"] = nn.BatchNorm2d(self.config.num_channels)
            layers[f"body_relu_{i}"] = nn.ReLU(inplace=True)

        # Last layer: Conv (no BN, no ReLU)
        layers["tail_conv"] = nn.Conv2d(
            in_channels=self.config.num_channels,
            out_channels=self.config.out_channels,
            kernel_size=self.config.kernel_size,
            padding=self.config.padding,
            bias=False,
        )

        return nn.Sequential(layers)

    def _initialize_weights(self):
        """Initialize weights based on config."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if self.config.weight_init == "kaiming":
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif self.config.weight_init == "orthogonal":
                    nn.init.orthogonal_(m.weight)
                elif self.config.weight_init == "xavier":
                    nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Noisy input (B, C, H, W)

        Returns:
            Denoised output (B, C, H, W)
        """
        residual = self.layers(x)

        if self.residual_learning:
            # Output = input - predicted_noise
            return x - residual
        else:
            # Direct mapping
            return residual


class DnCNNMultiScale(nn.Module):
    """
    Multi-scale DnCNN for handling different noise levels.
    Concatenates noise level map as additional input channel.
    """

    def __init__(self, config: Optional[DnCNNConfig] = None):
        super().__init__()
        self.config = config or DnCNNConfig()
        # Modify input channels to accept noise level map
        self.config.in_channels += 1  # +1 for noise level map

        self.dncnn = DnCNN(self.config)

    def forward(self, x: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Noisy input (B, C, H, W)
            noise_level: Noise level per image (B,) or scalar

        Returns:
            Denoised output
        """
        # Create noise level map
        if noise_level.dim() == 0:
            noise_level = noise_level.expand(x.size(0))
        elif noise_level.dim() == 1:
            pass
        else:
            raise ValueError("noise_level must be scalar or (B,)")

        noise_map = noise_level.view(-1, 1, 1, 1).expand(-1, 1, x.size(2), x.size(3))
        x_with_noise = torch.cat([x, noise_map], dim=1)

        return self.dncnn(x_with_noise)


def create_dncnn(
    depth: int = 17,
    num_channels: int = 64,
    in_channels: int = 1,
    use_bn: bool = True,
) -> DnCNN:
    """Factory function to create DnCNN with common configs."""
    config = DnCNNConfig(
        depth=depth,
        num_channels=num_channels,
        in_channels=in_channels,
        use_bn=use_bn,
    )
    return DnCNN(config)


# Pretrained model loading (placeholder for future)
def load_pretrained_dncnn(
    model_path: str,
    config: Optional[DnCNNConfig] = None,
    device: str = "cpu",
) -> DnCNN:
    """Load pretrained DnCNN weights."""
    model = DnCNN(config)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model