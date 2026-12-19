"""
Base classes for medical imaging modules.
"""

from medical_prediction_system.modules.base.dataset import BaseMedicalDataset
from medical_prediction_system.modules.base.model import BaseClassifier
from medical_prediction_system.modules.base.trainer import BaseTrainer
from medical_prediction_system.modules.base.evaluator import BaseEvaluator

__all__ = [
    "BaseMedicalDataset",
    "BaseClassifier",
    "BaseTrainer",
    "BaseEvaluator",
]