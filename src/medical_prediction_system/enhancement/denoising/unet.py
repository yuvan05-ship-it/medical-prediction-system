"""
U-Net for Medical Image Denoising.

Encoder-decoder with skip connections. Can use pretrained encoders (ResNet, EfficientNet)
via timm/segmentation_models.pytorch for transfer learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union
from dataclasses import dataclass
from collections import OrderedDict


try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False


try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


@dataclass
class UNetConfig:
    """Configuration for U-Net denoiser."""
    encoder: str = "resnet34"           # Encoder backbone
    encoder_weights: str = "imagenet"   # Pretrained weights
    decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16)
    decoder_attention_type: Optional[str] = None  # None, "scse"
    in_channels: int = 1                # Input channels
    out_channels: int = 1               # Output channels
    use_batchnorm: bool = True
    activation: Optional[str] = None    # Output activation (None, sigmoid, tanh)
    center: bool = False                # Add center block (for VGG-like encoders)


class UNetDenoiser(nn.Module):
    """
    U-Net for image denoising with optional pretrained encoder.

    Uses segmentation_models.pytorch (smp) for easy encoder swapping.
    Falls back to custom implementation if smp not available.
    """

    def __init__(self, config: Optional[UNetConfig] = None):
        super().__init__()
        self.config = config or UNetConfig()

        if SMP_AVAILABLE:
            self.model = self._build_smp_unet()
        else:
            self.model = self._build_custom_unet()

    def _build_smp_unet(self) -> nn.Module:
        """Build U-Net using segmentation_models.pytorch."""
        model = smp.Unet(
            encoder_name=self.config.encoder,
            encoder_weights=self.config.encoder_weights,
            in_channels=self.config.in_channels,
            classes=self.config.out_channels,
            decoder_channels=self.config.decoder_channels,
            decoder_attention_type=self.config.decoder_attention_type,
            activation=self.config.activation,
        )
        return model

    def _build_custom_unet(self) -> nn.Module:
        """Build custom U-Net implementation (fallback)."""
        return CustomUNet(self.config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class CustomUNet(nn.Module):
    """Custom U-Net implementation without external dependencies."""

    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config

        # Encoder
        self.encoders = nn.ModuleList()
        in_ch = config.in_channels
        for i, out_ch in enumerate([64, 128, 256, 512, 1024]):
            self.encoders.append(self._make_encoder_block(in_ch, out_ch))
            in_ch = out_ch

        # Center (bottleneck)
        self.center = self._make_encoder_block(1024, 1024)

        # Decoder
        self.decoders = nn.ModuleList()
        decoder_channels = list(config.decoder_channels)
        encoder_channels = [1024, 512, 256, 128, 64][:len(decoder_channels)]

        for i, (enc_ch, dec_ch) in enumerate(zip(encoder_channels, decoder_channels)):
            self.decoders.append(self._make_decoder_block(enc_ch + dec_ch, dec_ch))

        # Final output
        self.final_conv = nn.Conv2d(decoder_channels[-1], config.out_channels, kernel_size=1)

        # Activation
        if config.activation == "sigmoid":
            self.final_act = nn.Sigmoid()
        elif config.activation == "tanh":
            self.final_act = nn.Tanh()
        else:
            self.final_act = nn.Identity()

    def _make_encoder_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch) if self.config.use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch) if self.config.use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def _make_decoder_block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch) if self.config.use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch) if self.config.use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        skip_connections = []
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)

        # Center
        x = self.center(x)

        # Decoder
        for i, decoder in enumerate(self.decoders):
            skip = skip_connections[-(i + 1)]
            # Upsample x to match skip size if needed
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        # Final
        x = self.final_conv(x)
        x = self.final_act(x)
        return x


class AttentionUNet(nn.Module):
    """
    U-Net with Attention Gates for better feature selection.
    Reference: "Attention U-Net: Learning Where to Look for the Pancreas"
    """

    def __init__(self, config: Optional[UNetConfig] = None):
        super().__init__()
        self.config = config or UNetConfig()

        if not SMP_AVAILABLE:
            raise ImportError("segmentation_models_pytorch required for AttentionUNet")

        self.model = smp.Unet(
            encoder_name=self.config.encoder,
            encoder_weights=self.config.encoder_weights,
            in_channels=self.config.in_channels,
            classes=self.config.out_channels,
            decoder_channels=self.config.decoder_channels,
            decoder_attention_type="scse",  # Squeeze-and-excitation attention
            activation=self.config.activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ResidualUNet(nn.Module):
    """
    U-Net with residual learning (predicts noise residual).
    Output = input - predicted_noise
    """

    def __init__(self, config: Optional[UNetConfig] = None):
        super().__init__()
        self.config = config or UNetConfig()
        self.unet = UNetDenoiser(self.config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        predicted_noise = self.unet(x)
        return x - predicted_noise


def create_unet(
    encoder: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 1,
    out_channels: int = 1,
    decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16),
    attention: bool = False,
    residual: bool = False,
) -> nn.Module:
    """
    Factory function to create U-Net variants.

    Args:
        encoder: Encoder backbone name (timm/smp compatible)
        encoder_weights: Pretrained weights
        in_channels: Input channels
        out_channels: Output channels
        decoder_channels: Decoder channel sizes
        attention: Use Attention U-Net
        residual: Use residual learning

    Returns:
        U-Net model
    """
    config = UNetConfig(
        encoder=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        out_channels=out_channels,
        decoder_channels=decoder_channels,
    )

    if residual:
        return ResidualUNet(config)
    elif attention:
        return AttentionUNet(config)
    else:
        return UNetDenoiser(config)


def load_pretrained_unet(
    model_path: str,
    config: Optional[UNetConfig] = None,
    device: str = "cpu",
) -> UNetDenoiser:
    """Load pretrained U-Net weights."""
    model = UNetDenoiser(config)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model