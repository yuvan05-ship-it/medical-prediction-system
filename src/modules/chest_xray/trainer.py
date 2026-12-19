"""
Chest X-ray Trainer.

Training pipeline with CheXpert-specific configurations.
"""

from typing import Optional, Dict, Any
from medical_prediction_system.modules.base.trainer import BaseTrainer, TrainerConfig
from medical_prediction_system.modules.chest_xray.model import ChestXrayClassifier, create_chest_xray_classifier
from medical_prediction_system.common.config import load_module_config


class ChestXrayTrainer(BaseTrainer):
    """Chest X-ray specific trainer."""

    def __init__(
        self,
        model: Optional[ChestXrayClassifier] = None,
        config: Optional[TrainerConfig] = None,
        class_weights: Optional[Any] = None,
    ):
        if model is None:
            model = create_chest_xray_classifier()

        if config is None:
            cfg = load_module_config("chest_xray")
            config = TrainerConfig(
                max_epochs=cfg.training.epochs,
                batch_size=cfg.training.batch_size,
                val_batch_size=cfg.training.val_batch_size if hasattr(cfg.training, 'val_batch_size') else 32,
                early_stopping_patience=cfg.training.early_stopping_patience,
                optimizer=cfg.training.optimizer.name if hasattr(cfg.training, 'optimizer') else "adamw",
                lr=cfg.training.optimizer.lr if hasattr(cfg.training, 'optimizer') else 5e-5,
                weight_decay=cfg.training.optimizer.weight_decay if hasattr(cfg.training, 'optimizer') else 1e-4,
                scheduler=cfg.training.scheduler.name if hasattr(cfg.training, 'scheduler') else "cosine_annealing_warm_restarts",
                scheduler_params={
                    "t_0": cfg.training.scheduler.t_0 if hasattr(cfg.training, 'scheduler') else 10,
                    "t_mult": cfg.training.scheduler.t_mult if hasattr(cfg.training, 'scheduler') else 2,
                    "eta_min": cfg.training.scheduler.eta_min if hasattr(cfg.training, 'scheduler') else 1e-6,
                    "warmup_epochs": cfg.training.scheduler.warmup_epochs if hasattr(cfg.training, 'scheduler') else 3,
                },
                loss_fn="bce",
                save_dir="models/chest_xray",
            )

        super().__init__(model, config, class_weights, model.get_pathology_names())


def train_chest_xray(
    use_enhancement: bool = False,
    enhancement_config: Optional[Any] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
) -> str:
    """
    Train chest X-ray classifier.

    Args:
        use_enhancement: Train on enhanced images
        enhancement_config: Enhancement pipeline config
        epochs: Override epochs
        batch_size: Override batch size
        lr: Override learning rate

    Returns:
        Path to best model checkpoint
    """
    from medical_prediction_system.modules.chest_xray.dataset import create_chest_xray_dataloaders
    from medical_prediction_system.common.utils import set_seed

    set_seed(42)

    # Create dataloaders
    dataloaders = create_chest_xray_dataloaders(
        batch_size=batch_size or 16,
        val_batch_size=32,
        use_enhancement=use_enhancement,
        enhancement_config=enhancement_config,
    )

    # Get class weights from training dataset
    class_weights = dataloaders["train"].dataset.get_class_weights()

    # Create trainer
    trainer = ChestXrayTrainer(class_weights=class_weights)

    if epochs:
        trainer.config.max_epochs = epochs
    if lr:
        trainer.config.lr = lr

    # Train
    trainer.fit(dataloaders["train"], dataloaders["val"])

    # Return best model path
    return trainer.lightning_module.trainer.checkpoint_callback.best_model_path


def train_chest_xray_comparison(
    epochs: int = 30,
    batch_size: int = 16,
) -> Dict[str, str]:
    """
    Train on both raw and enhanced images for comparison.

    Returns:
        Dictionary with 'raw' and 'enhanced' model paths
    """
    from medical_prediction_system.enhancement.pipeline import PipelineConfig

    # Enhancement config
    enh_config = PipelineConfig(
        denoising_enabled=True,
        denoising_method="nlm",
        nlm_h=10.0,
        contrast_enabled=True,
        clahe_clip_limit=2.0,
        sharpening_enabled=True,
        unsharp_amount=1.5,
    )

    print("=" * 60)
    print("Training on RAW images")
    print("=" * 60)
    raw_path = train_chest_xray(
        use_enhancement=False,
        epochs=epochs,
        batch_size=batch_size,
    )

    print("\n" + "=" * 60)
    print("Training on ENHANCED images")
    print("=" * 60)
    enhanced_path = train_chest_xray(
        use_enhancement=True,
        enhancement_config=enh_config,
        epochs=epochs,
        batch_size=batch_size,
    )

    return {
        "raw": raw_path,
        "enhanced": enhanced_path,
    }