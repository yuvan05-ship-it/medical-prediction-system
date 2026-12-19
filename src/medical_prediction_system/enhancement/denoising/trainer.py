"""
Denoising Trainer and Loss Functions.

Provides training infrastructure for denoising models (NLM, DnCNN, U-Net).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


@dataclass
class DenoisingConfig:
    """Configuration for denoising training."""
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_epochs: int = 100
    warmup_epochs: int = 5
    loss_type: str = "mse"  # mse, l1, charbonnier, ssim
    ssim_weight: float = 0.1
    perceptual_weight: float = 0.0


class DenoisingLoss(nn.Module):
    """
    Combined loss for denoising training.

    Supports MSE, L1, Charbonnier, and SSIM losses.
    """

    def __init__(self, config: DenoisingConfig):
        super().__init__()
        self.config = config
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

    def charbonnier_loss(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Charbonnier loss (robust L1)."""
        return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))

    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
        """SSIM loss approximation."""
        # Simplified SSIM - in practice use torchmetrics or piq
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=window_size//2)
        mu_y = F.avg_pool2d(target, window_size, stride=1, padding=window_size//2)

        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x2 = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size//2) - mu_x2
        sigma_y2 = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size//2) - mu_y2
        sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size//2) - mu_xy

        ssim_num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
        ssim_den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
        ssim = ssim_num / (ssim_den + 1e-8)

        return 1 - ssim.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined loss."""
        if self.config.loss_type == "mse":
            loss = self.mse_loss(pred, target)
        elif self.config.loss_type == "l1":
            loss = self.l1_loss(pred, target)
        elif self.config.loss_type == "charbonnier":
            loss = self.charbonnier_loss(pred, target)
        else:
            loss = self.mse_loss(pred, target)

        # Add SSIM loss if weighted
        if self.config.ssim_weight > 0:
            ssim_l = self.ssim_loss(pred, target)
            loss = loss + self.config.ssim_weight * ssim_l

        return loss


class DenoisingTrainer(pl.LightningModule):
    """
    PyTorch Lightning trainer for denoising models.

    Supports NLM, DnCNN, and U-Net denoisers.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[DenoisingConfig] = None,
        model_name: str = "denoiser",
    ):
        super().__init__()
        self.model = model
        self.config = config or DenoisingConfig()
        self.model_name = model_name
        self.loss_fn = DenoisingLoss(self.config)

        # Save hyperparameters
        self.save_hyperparameters(ignore=["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        noisy, clean = batch
        denoised = self(noisy)
        loss = self.loss_fn(denoised, clean)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        noisy, clean = batch
        denoised = self(noisy)
        loss = self.loss_fn(denoised, clean)

        # Compute PSNR
        mse = F.mse_loss(denoised, clean)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))

        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_psnr", psnr, prog_bar=True, on_epoch=True)
        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        noisy, clean = batch
        denoised = self(noisy)
        loss = self.loss_fn(denoised, clean)

        mse = F.mse_loss(denoised, clean)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))

        return {"test_loss": loss, "test_psnr": psnr}

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.config.max_epochs - self.config.warmup_epochs,
            eta_min=self.config.learning_rate * 0.01,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_train_epoch_start(self):
        """Log learning rate."""
        if self.trainer and self.trainer.optimizers:
            lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log("lr", lr, prog_bar=False)


def create_denoising_trainer(
    model: nn.Module,
    config: Optional[DenoisingConfig] = None,
    model_name: str = "denoiser",
) -> DenoisingTrainer:
    """Factory function to create denoising trainer."""
    return DenoisingTrainer(model, config, model_name)