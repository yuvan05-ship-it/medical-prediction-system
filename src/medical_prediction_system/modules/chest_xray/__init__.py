"""
Chest X-ray Module (CheXpert / ChestX-ray14 / MIMIC-CXR).

Reference module for multi-label pathology classification.
"""

from medical_prediction_system.modules.chest_xray.dataset import ChestXrayDataset, CHEXPERT_LABELS
from medical_prediction_system.modules.chest_xray.model import ChestXrayClassifier
from medical_prediction_system.modules.chest_xray.trainer import ChestXrayTrainer
from medical_prediction_system.modules.chest_xray.evaluator import ChestXrayEvaluator

# Alias for API compatibility
CHEST_XRAY_PATHOLOGIES = CHEXPERT_LABELS

__all__ = [
    "ChestXrayDataset",
    "ChestXrayClassifier",
    "ChestXrayTrainer",
    "ChestXrayEvaluator",
    "CHEXPERT_LABELS",
    "CHEST_XRAY_PATHOLOGIES",
]