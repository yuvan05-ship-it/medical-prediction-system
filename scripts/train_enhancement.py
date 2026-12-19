#!/usr/bin/env python
"""
Training script for enhancement models (DnCNN, U-Net).

Usage:
    python scripts/train_enhancement.py --model dncnn --config configs/enhancement.yaml
    python scripts/train_enhancement.py --model unet --config configs/enhancement.yaml
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from medical_prediction_system.enhancement.denoising.dncnn import create_dncnn
from medical_prediction_system.enhancement.denoising.unet import create_unet
from medical_prediction_system.enhancement.synthetic_data.generator import SyntheticDataGenerator
from medical_prediction_system.common.config import load_config
from medical_prediction_system.common.utils import set_seed


class DenoisingDataset(Dataset):
    """Dataset for denoising training: pairs of noisy/clean images."""

    def __init__(self, noisy_dir: str, clean_dir: str, patch_size: int = 64, stride: int = 32, augment: bool = True):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.patch_size = patch_size
        self.stride = stride
        self.augment = augment

        # Find paired files
        self.noisy_files = sorted(self.noisy_dir.glob("*.png"))
        self.clean_files = sorted(self.clean_dir.glob("*.png"))

        # Verify pairing
        assert len(self.noisy_files) == len(self.clean_files), "Mismatched noisy/clean files"

        self.patches = self._extract_patches()

        # Augmentation
        if self.augment:
            import albumentations as A
            from albumentations.pytorch import ToTensorV2
            import cv2
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
                ToTensorV2(),
            ])
        else:
            from albumentations.pytorch import ToTensorV2
            self.transform = A.Compose([ToTensorV2()])

    def _extract_patches(self) -> list:
        """Extract patches from all image pairs."""
        patches = []
        for noisy_path, clean_path in zip(self.noisy_files, self.clean_files):
            noisy = cv2.imread(str(noisy_path), cv2.IMREAD_GRAYSCALE)
            clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)

            if noisy is None or clean is None:
                continue

            h, w = noisy.shape
            for y in range(0, h - self.patch_size + 1, self.stride):
                for x in range(0, w - self.patch_size + 1, self.stride):
                    noisy_patch = noisy[y:y+self.patch_size, x:x+self.patch_size]
                    clean_patch = clean[y:y+self.patch_size, x:x+self.patch_size]
                    patches.append((noisy_patch, clean_patch))

        return patches

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        noisy_patch, clean_patch = self.patches[idx]

        # Normalize to 0-1
        noisy_patch = noisy_patch.astype(np.float32) / 255.0
        clean_patch = clean_patch.astype(np.float32) / 255.0

        # Apply transforms
        transformed = self.transform(image=noisy_patch, mask=clean_patch)
        noisy_tensor = transformed["image"].unsqueeze(0)  # Add channel dim
        clean_tensor = transformed["mask"].unsqueeze(0)

        return noisy_tensor, clean_tensor


class DenoisingLightningModule(pl.LightningModule):
    """Lightning module for denoising training."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: str = "mse",
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        mse_ssim_alpha: float = 0.84,
    ):
        super().__init__()
        self.model = model
        self.loss_fn_name = loss_fn
        self.lr = lr
        self.weight_decay = weight_decay
        self.mse_ssim_alpha = mse_ssim_alpha

        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

        # SSIM loss (using piq if available)
        try:
            import piq
            self.ssim_loss = piq.SSIMLoss(data_range=1.0)
            self.has_piq = True
        except ImportError:
            self.has_piq = False

    def forward(self, x):
        return self.model(x)

    def _compute_loss(self, pred, target):
        if self.loss_fn_name == "mse":
            return self.mse_loss(pred, target)
        elif self.loss_fn_name == "l1":
            return self.l1_loss(pred, target)
        elif self.loss_fn_name == "charbonnier":
            eps = 1e-3
            return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))
        elif self.loss_fn_name == "ssim":
            if self.has_piq:
                return 1 - self.ssim_loss(pred, target)
            else:
                return self.mse_loss(pred, target)
        elif self.loss_fn_name == "mse_ssim":
            if self.has_piq:
                mse = self.mse_loss(pred, target)
                ssim = 1 - self.ssim_loss(pred, target)
                return self.mse_ssim_alpha * mse + (1 - self.mse_ssim_alpha) * ssim
            else:
                return self.mse_loss(pred, target)
        else:
            return self.mse_loss(pred, target)

    def training_step(self, batch, batch_idx):
        noisy, clean = batch
        pred = self(noisy)
        loss = self._compute_loss(pred, clean)

        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        noisy, clean = batch
        pred = self(noisy)
        loss = self._compute_loss(pred, clean)

        # PSNR
        mse = self.mse_loss(pred, clean)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_psnr", psnr, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def train_dncnn(config, args):
    """Train DnCNN model."""
    # Create datasets
    train_dataset = DenoisingDataset(
        config.data.synthetic_dir + "/train/noisy",
        config.data.synthetic_dir + "/train/clean",
        patch_size=config.denoising_training.patch_size,
        stride=config.denoising_training.stride,
        augment=config.denoising_training.augment,
    )

    val_dataset = DenoisingDataset(
        config.data.synthetic_dir + "/val/noisy",
        config.data.synthetic_dir + "/val/clean",
        patch_size=config.denoising_training.patch_size,
        stride=config.denoising_training.stride,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.project.num_workers,
        pin_memory=config.project.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.val_batch_size,
        shuffle=False,
        num_workers=config.project.num_workers,
        pin_memory=config.project.pin_memory,
    )

    # Create model
    model = create_dncnn(
        depth=config.enhancement.pipeline.denoising.dncnn.depth,
        num_channels=config.enhancement.pipeline.denoising.dncnn.num_channels,
        in_channels=1,
    )

    # Lightning module
    lightning_module = DenoisingLightningModule(
        model=model,
        loss_fn=config.denoising_training.loss,
        lr=config.training.optimizer.lr,
        weight_decay=config.training.optimizer.weight_decay,
        mse_ssim_alpha=config.denoising_training.mse_ssim_alpha,
    )

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath="models/enhancement",
            filename="dncnn-{epoch:03d}-{val_psnr:.2f}",
            monitor="val_psnr",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val_psnr",
            mode="max",
            patience=config.training.early_stopping_patience,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Logger
    logger = WandbLogger(
        project=config.logging.wandb.project,
        name="dncnn-denoising",
        tags=config.logging.wandb.tags + ["dncnn"],
    ) if config.logging.wandb.enabled else None

    # Trainer
    trainer = pl.Trainer(
        max_epochs=config.training.epochs,
        accelerator=config.project.device if config.project.device != "auto" else "auto",
        devices=config.project.num_gpus,
        precision=config.training.precision,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=config.training.gradient_clip_val,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
    )

    trainer.fit(lightning_module, train_loader, val_loader)

    return trainer.checkpoint_callback.best_model_path


def train_unet(config, args):
    """Train U-Net model."""
    # Similar to DnCNN but with U-Net
    train_dataset = DenoisingDataset(
        config.data.synthetic_dir + "/train/noisy",
        config.data.synthetic_dir + "/train/clean",
        patch_size=config.denoising_training.patch_size,
        stride=config.denoising_training.stride,
        augment=config.denoising_training.augment,
    )

    val_dataset = DenoisingDataset(
        config.data.synthetic_dir + "/val/noisy",
        config.data.synthetic_dir + "/val/clean",
        patch_size=config.denoising_training.patch_size,
        stride=config.denoising_training.stride,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.project.num_workers,
        pin_memory=config.project.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.val_batch_size,
        shuffle=False,
        num_workers=config.project.num_workers,
        pin_memory=config.project.pin_memory,
    )

    model = create_unet(
        encoder=config.enhancement.pipeline.denoising.unet.encoder,
        encoder_weights=config.enhancement.pipeline.denoising.unet.encoder_weights,
        in_channels=1,
        out_channels=1,
        decoder_channels=tuple(config.enhancement.pipeline.denoising.unet.decoder_channels),
    )

    lightning_module = DenoisingLightningModule(
        model=model,
        loss_fn=config.denoising_training.loss,
        lr=config.training.optimizer.lr,
        weight_decay=config.training.optimizer.weight_decay,
        mse_ssim_alpha=config.denoising_training.mse_ssim_alpha,
    )

    callbacks = [
        ModelCheckpoint(
            dirpath="models/enhancement",
            filename="unet-{epoch:03d}-{val_psnr:.2f}",
            monitor="val_psnr",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val_psnr",
            mode="max",
            patience=config.training.early_stopping_patience,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    logger = WandbLogger(
        project=config.logging.wandb.project,
        name="unet-denoising",
        tags=config.logging.wandb.tags + ["unet"],
    ) if config.logging.wandb.enabled else None

    trainer = pl.Trainer(
        max_epochs=config.training.epochs,
        accelerator=config.project.device if config.project.device != "auto" else "auto",
        devices=config.project.num_gpus,
        precision=config.training.precision,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=config.training.gradient_clip_val,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
    )

    trainer.fit(lightning_module, train_loader, val_loader)

    return trainer.checkpoint_callback.best_model_path


def main():
    parser = argparse.ArgumentParser(description="Train enhancement denoising models")
    parser.add_argument("--model", type=str, choices=["dncnn", "unet"], default="dncnn",
                        help="Model to train")
    parser.add_argument("--config", type=str, default="configs/enhancement.yaml",
                        help="Path to config file")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Load config
    config = load_config("enhancement")

    # Override config with args
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.optimizer.lr = args.lr

    # Create output directories
    os.makedirs("models/enhancement", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Train
    if args.model == "dncnn":
        best_path = train_dncnn(config, args)
    else:
        best_path = train_unet(config, args)

    print(f"Training complete. Best model: {best_path}")


if __name__ == "__main__":
    import numpy as np
    import cv2
    main()