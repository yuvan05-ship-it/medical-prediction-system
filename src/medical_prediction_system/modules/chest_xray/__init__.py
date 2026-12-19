"""
Chest X-ray Module (CheXpert / ChestX-ray14 / MIMIC-CXR).

Reference module for multi-label pathology classification.
"""

from medical_prediction_system.modules.chest_xray.dataset import ChestXrayDataset
from medical_prediction_system.modules.chest_xray.model import ChestXrayClassifier
from medical_prediction_system.modules.chest_xray.trainer import ChestXrayTrainer
from medical_prediction_system.modules.chest_xray.evaluator import ChestXrayEvaluator

__all__ = [
    "ChestXrayDataset",
    "ChestXrayClassifier",
    "ChestXrayTrainer",
    "ChestXrayEvaluator",
]