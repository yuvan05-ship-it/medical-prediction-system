"""
Base Trainer for Medical Imaging Modules.

Handles training loop, validation, checkpointing, and logging.
Supports class weights, mixed precision, and various schedulers.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    StochasticWeightAveraging,
)
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger

from medical_prediction_system.common.config import load_config
from medical_prediction_system.common.metrics import MetricsTracker
from medical_prediction_system.common.utils import set_seed


@dataclass
class TrainerConfig:
    """Configuration for trainer."""
    max_epochs: int = 50
    batch_size: int = 32
    val_batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    accelerator: str = "auto"
    devices: Union[int, str] = "auto"
    precision: str = "16-mixed"
    gradient_clip_val: float = 1.0
    accumulate_grad_batches: int = 1
    early_stopping_patience: int = 10
    early_stopping_monitor: str = "val_f1_macro"
    early_stopping_mode: str = "max"
    save_top_k: int = 3
    save_dir: str = "models"
    log_every_n_steps: int = 50
    use_swa: bool = False
    swa_start: float = 0.8
    compile_model: bool = False

    # Optimizer
    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)

    # Scheduler
    scheduler: str = "cosine_annealing_warm_restarts"
    scheduler_params: Dict[str, Any] = None

    # Loss
    loss_fn: str = "bce"  # bce, bce_logits, ce, focal, asymmetric
    loss_params: Dict[str, Any] = None

    # Class weights
    use_class_weights: bool = True


class BaseTrainer:
    """
    Base trainer for medical imaging classifiers.

    Features:
    - PyTorch Lightning integration
    - Automatic class weight handling
    - Multiple loss functions (BCE, Focal, Asymmetric)
    - Learning rate scheduling
    - Model checkpointing
    - WandB/TensorBoard logging
    - SWA (Stochastic Weight Averaging)
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        class_weights: Optional[torch.Tensor] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.config = config
        self.class_weights = class_weights
        self.class_names = class_names or [f"class_{i}" for i in range(model.config.num_classes)]

        # Setup
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.accelerator != "cpu" else "cpu")
        self.model.to(self.device)

        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        # Loss function
        self.criterion = self._build_loss()

        # Optimizer
        self.optimizer = self._build_optimizer()

        # Scheduler
        self.scheduler = self._build_scheduler()

        # Metrics tracker
        task_type = getattr(model.config, "task_type", "multilabel")
        self.train_metrics = MetricsTracker(task_type=task_type, num_classes=model.config.num_classes, class_names=self.class_names)
        self.val_metrics = MetricsTracker(task_type=task_type, num_classes=model.config.num_classes, class_names=self.class_names)

        # Lightning module for training
        self.lightning_module = self._create_lightning_module()

    def _build_loss(self) -> nn.Module:
        """Build loss function."""
        loss_name = self.config.loss_fn.lower()
        params = self.config.loss_params or {}

        if loss_name == "bce":
            if self.class_weights is not None and self.config.use_class_weights:
                pos_weight = self.class_weights.to(self.device)
            else:
                pos_weight = None
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        elif loss_name == "bce_logits":
            if self.class_weights is not None and self.config.use_class_weights:
                pos_weight = self.class_weights.to(self.device)
            else:
                pos_weight = None
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        elif loss_name == "ce":
            weight = self.class_weights.to(self.device) if self.class_weights is not None and self.config.use_class_weights else None
            return nn.CrossEntropyLoss(weight=weight)

        elif loss_name == "focal":
            return FocalLoss(
                alpha=params.get("alpha", 0.25),
                gamma=params.get("gamma", 2.0),
                reduction=params.get("reduction", "mean"),
            )

        elif loss_name == "asymmetric":
            return AsymmetricLoss(
                gamma_neg=params.get("gamma_neg", 4),
                gamma_pos=params.get("gamma_pos", 1),
                clip=params.get("clip", 0.05),
            )

        else:
            # Default to BCE
            pos_weight = self.class_weights.to(self.device) if self.class_weights is not None and self.config.use_class_weights else None
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def _build_optimizer(self) -> optim.Optimizer:
        """Build optimizer."""
        opt_name = self.config.optimizer.lower()

        # Different LR for backbone and head
        backbone_params = []
        head_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "head" in name or "classifier" in name or "fc" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        param_groups = [
            {"params": backbone_params, "lr": self.config.lr},
            {"params": head_params, "lr": self.config.lr * 10},  # Higher LR for head
        ]

        if opt_name == "adamw":
            return optim.AdamW(param_groups, weight_decay=self.config.weight_decay, betas=self.config.betas)
        elif opt_name == "adam":
            return optim.Adam(param_groups, weight_decay=self.config.weight_decay, betas=self.config.betas)
        elif opt_name == "sgd":
            return optim.SGD(param_groups, momentum=0.9, weight_decay=self.config.weight_decay, nesterov=True)
        else:
            return optim.AdamW(param_groups, weight_decay=self.config.weight_decay, betas=self.config.betas)

    def _build_scheduler(self):
        """Build learning rate scheduler."""
        sched_name = self.config.scheduler.lower()
        params = self.config.scheduler_params or {}

        if sched_name == "cosine_annealing":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.max_epochs, eta_min=params.get("eta_min", 1e-6)
            )
        elif sched_name == "cosine_annealing_warm_restarts":
            return optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=params.get("t_0", 10),
                T_mult=params.get("t_mult", 2),
                eta_min=params.get("eta_min", 1e-6),
            )
        elif sched_name == "one_cycle":
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.lr,
                total_steps=self.config.max_epochs,
                pct_start=params.get("pct_start", 0.3),
            )
        elif sched_name == "reduce_lr_on_plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=params.get("mode", "max"),
                factor=params.get("factor", 0.5),
                patience=params.get("patience", 5),
                min_lr=params.get("min_lr", 1e-6),
            )
        elif sched_name == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=params.get("step_size", 20),
                gamma=params.get("gamma", 0.1),
            )
        else:
            return None

    def _create_lightning_module(self):
        """Create PyTorch Lightning module."""
        config = self.config
        model = self.model
        criterion = self.criterion
        optimizer = self.optimizer
        scheduler = self.scheduler
        train_metrics = self.train_metrics
        val_metrics = self.val_metrics
        class_names = self.class_names

        class LitModule(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.model = model
                self.criterion = criterion
                self.optimizer = optimizer
                self.scheduler = scheduler
                self.train_metrics = train_metrics
                self.val_metrics = val_metrics
                self.class_names = class_names
                self.config = config

            def forward(self, x):
                return self.model(x)

            def training_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)

                # Loss
                if isinstance(self.criterion, nn.BCEWithLogitsLoss):
                    loss = self.criterion(logits, y)
                    preds = torch.sigmoid(logits)
                else:
                    loss = self.criterion(logits, y)
                    preds = logits

                # Metrics
                self.train_metrics.update(y.detach().cpu(), (preds > 0.5).int().detach().cpu(), preds.detach().cpu())

                self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
                return loss

            def validation_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)

                if isinstance(self.criterion, nn.BCEWithLogitsLoss):
                    loss = self.criterion(logits, y)
                    preds = torch.sigmoid(logits)
                else:
                    loss = self.criterion(logits, y)
                    preds = logits

                self.val_metrics.update(y.detach().cpu(), (preds > 0.5).int().detach().cpu(), preds.detach().cpu())

                self.log("val_loss", loss, prog_bar=True, on_epoch=True)
                return loss

            def on_train_epoch_end(self):
                metrics = self.train_metrics.compute()
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        self.log(f"train_{k}", v, on_epoch=True)
                self.train_metrics.reset()

                # Unfreeze backbone if needed
                if hasattr(self.model, "unfreeze_after_epoch"):
                    self.model.unfreeze_after_epoch(self.current_epoch)

            def on_validation_epoch_end(self):
                metrics = self.val_metrics.compute()
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        self.log(f"val_{k}", v, on_epoch=True)
                self.val_metrics.reset()

            def configure_optimizers(self):
                if self.scheduler is None:
                    return self.optimizer

                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    return {
                        "optimizer": self.optimizer,
                        "lr_scheduler": {
                            "scheduler": self.scheduler,
                            "monitor": "val_f1_macro",
                            "interval": "epoch",
                            "frequency": 1,
                        },
                    }
                return {
                    "optimizer": self.optimizer,
                    "lr_scheduler": {
                        "scheduler": self.scheduler,
                        "interval": "epoch",
                    },
                }

        return LitModule()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        logger: Optional[Any] = None,
        callbacks: Optional[List] = None,
    ):
        """Train the model."""
        # Default callbacks
        if callbacks is None:
            callbacks = []

        # Add standard callbacks
        callbacks.extend([
            ModelCheckpoint(
                dirpath=Path(self.config.save_dir) / self.model.config.backbone,
                filename="{epoch:03d}-{val_f1_macro:.4f}",
                monitor=self.config.early_stopping_monitor,
                mode=self.config.early_stopping_mode,
                save_top_k=self.config.save_top_k,
                save_last=True,
            ),
            EarlyStopping(
                monitor=self.config.early_stopping_monitor,
                mode=self.config.early_stopping_mode,
                patience=self.config.early_stopping_patience,
                verbose=True,
            ),
            LearningRateMonitor(logging_interval="epoch"),
        ])

        if self.config.use_swa:
            callbacks.append(StochasticWeightAveraging(swa_epoch_start=int(self.config.max_epochs * self.config.swa_start)))

        # Logger
        if logger is None and self.config.save_dir:
            logger = TensorBoardLogger(self.config.save_dir, name=self.model.config.backbone)

        # Trainer
        trainer = pl.Trainer(
            max_epochs=self.config.max_epochs,
            accelerator=self.config.accelerator,
            devices=self.config.devices,
            precision=self.config.precision,
            gradient_clip_val=self.config.gradient_clip_val,
            accumulate_grad_batches=self.config.accumulate_grad_batches,
            callbacks=callbacks,
            logger=logger,
            log_every_n_steps=self.config.log_every_n_steps,
        )

        trainer.fit(self.lightning_module, train_loader, val_loader)

        return trainer


# Custom loss functions

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for multi-label classification."""

    def __init__(self, gamma_neg: float = 4, gamma_pos: float = 1, clip: float = 0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(inputs)
        xs_neg = 1 - xs_pos

        if self.clip > 0:
            xs_neg = xs_neg + self.clip
            xs_neg = xs_neg.clamp(max=1)

        los_pos = targets * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=1e-8))
        loss = los_pos + los_neg

        # Asymmetric focusing
        pt = torch.exp(-loss)
        loss = loss * ((1 - pt) ** (self.gamma_pos * targets + self.gamma_neg * (1 - targets)))

        return -loss.mean()