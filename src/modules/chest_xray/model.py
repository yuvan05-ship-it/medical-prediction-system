"""
Chest X-ray Classifier.

Multi-label pathology classification using DenseNet/ResNet/EfficientNet backbones.
"""

from typing import Optional, List
from medical_prediction_system.modules.base.model import BaseClassifier, ModelConfig, create_classifier


class ChestXrayClassifier(BaseClassifier):
    """
    Chest X-ray pathology classifier.

    Default: DenseNet121 backbone (standard for CheXpert)
    Supports 14 CheXpert pathologies.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(
                backbone="densenet121",
                pretrained=True,
                num_classes=14,
                in_channels=3,
                dropout=0.3,
                hidden_dim=512,
                pool="avg",
                freeze_backbone=False,
                freeze_epochs=5,
                task_type="multilabel",
                use_gradcam=True,
            )
        super().__init__(config)

    def get_pathology_names(self) -> List[str]:
        """Get list of pathology names."""
        return [
            "No Finding",
            "Enlarged Cardiomediastinum",
            "Cardiomegaly",
            "Lung Opacity",
            "Lung Lesion",
            "Edema",
            "Consolidation",
            "Pneumonia",
            "Atelectasis",
            "Pneumothorax",
            "Pleural Effusion",
            "Pleural Other",
            "Fracture",
            "Support Devices",
        ]


def create_chest_xray_classifier(config_path: str = "configs/chest_xray.yaml") -> ChestXrayClassifier:
    """Create classifier from config file."""
    from medical_prediction_system.common.config import load_module_config

    config = load_module_config("chest_xray")

    model_config = ModelConfig(
        backbone=config.model.backbone,
        pretrained=config.model.pretrained,
        num_classes=config.module.num_classes,
        in_channels=3,
        dropout=config.model.dropout,
        hidden_dim=config.model.hidden_dim,
        pool=config.model.pool,
        freeze_backbone=config.model.freeze_backbone,
        freeze_epochs=config.model.freeze_epochs,
        task_type=config.module.task_type,
        use_gradcam=True,
    )

    return ChestXrayClassifier(model_config)