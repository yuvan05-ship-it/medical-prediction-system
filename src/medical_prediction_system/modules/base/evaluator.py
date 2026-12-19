"""
Base Evaluator for Medical Imaging Modules.

Comprehensive evaluation with metrics, confusion matrices, and Grad-CAM.
Compares raw vs enhanced input performance.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, List, Tuple, Any, Union
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from medical_prediction_system.common.metrics import MetricsTracker, calculate_confusion_matrix
from medical_prediction_system.explainability.gradcam import GradCAM
from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, PipelineConfig


class BaseEvaluator:
    """
    Comprehensive evaluator for medical classifiers.

    Features:
    - Standard metrics (accuracy, F1, AUC, etc.)
    - Per-class metrics
    - Confusion matrices
    - Grad-CAM heatmaps
    - Raw vs Enhanced comparison
    - Bootstrap confidence intervals
    - Visualization
    """

    def __init__(
        self,
        model: nn.Module,
        class_names: List[str],
        task_type: str = "multilabel",
        device: str = "auto",
        enhancement_config: Optional[PipelineConfig] = None,
    ):
        self.model = model
        self.class_names = class_names
        self.task_type = task_type
        self.num_classes = len(class_names)

        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Enhancement pipeline for comparison
        self.enhancement = None
        if enhancement_config:
            self.enhancement = EnhancementPipeline(enhancement_config)

        # Grad-CAM
        self.gradcam = GradCAM(model) if hasattr(model, "get_activations") else None

    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False,
        use_enhancement: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate model on dataloader.

        Args:
            dataloader: Validation/test dataloader
            return_predictions: Return raw predictions
            use_enhancement: Apply enhancement before inference

        Returns:
            Dictionary with metrics and optionally predictions
        """
        metrics_tracker = MetricsTracker(
            task_type=self.task_type,
            num_classes=self.num_classes,
            class_names=self.class_names,
            compute_per_class=True,
            compute_ci=True,
        )

        all_predictions = []
        all_targets = []
        all_scores = []

        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                x, y = batch
                x = x.to(self.device)

                # Apply enhancement if requested
                if use_enhancement and self.enhancement is not None:
                    x = self._apply_enhancement_batch(x)

                logits = self.model(x)

                # Get predictions based on task type
                if self.task_type == "multilabel":
                    scores = torch.sigmoid(logits)
                    preds = (scores > 0.5).int()
                elif self.task_type == "binary":
                    scores = torch.sigmoid(logits)
                    preds = (scores > 0.5).int()
                else:
                    scores = torch.softmax(logits, dim=1)
                    preds = scores.argmax(dim=1)

                metrics_tracker.update(y, preds.cpu(), scores.cpu())

                if return_predictions:
                    all_predictions.append(preds.cpu())
                    all_targets.append(y)
                    all_scores.append(scores.cpu())

        metrics = metrics_tracker.compute()

        result = {"metrics": metrics}
        if return_predictions:
            result["predictions"] = torch.cat(all_predictions) if all_predictions else None
            result["targets"] = torch.cat(all_targets) if all_targets else None
            result["scores"] = torch.cat(all_scores) if all_scores else None

        return result

    def _apply_enhancement_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Apply enhancement to batch of images."""
        enhanced = []
        for i in range(x.shape[0]):
            img = x[i].cpu().numpy()
            # Convert from (C, H, W) to (H, W, C)
            if img.shape[0] == 3:
                img = np.transpose(img, (1, 2, 0))
            # Denormalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = img * std + mean
            img = np.clip(img, 0, 1)
            img = (img * 255).astype(np.uint8)

            # Enhance
            enhanced_img = self.enhancement.enhance(img)

            # Normalize back
            enhanced_img = enhanced_img.astype(np.float32) / 255.0
            enhanced_img = (enhanced_img - mean) / std
            enhanced_img = np.transpose(enhanced_img, (2, 0, 1))
            enhanced.append(enhanced_img)

        return torch.from_numpy(np.stack(enhanced)).to(self.device)

    def compare_raw_vs_enhanced(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, Dict[str, float]]:
        """Compare performance on raw vs enhanced images."""
        print("Evaluating on raw images...")
        raw_results = self.evaluate(dataloader, use_enhancement=False)

        print("Evaluating on enhanced images...")
        enhanced_results = self.evaluate(dataloader, use_enhancement=True)

        return {
            "raw": raw_results["metrics"],
            "enhanced": enhanced_results["metrics"],
        }

    def get_confusion_matrix(
        self,
        dataloader: DataLoader,
        normalize: Optional[str] = None,
    ) -> np.ndarray:
        """Get confusion matrix."""
        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(self.device)
                logits = self.model(x)

                if self.task_type == "multilabel":
                    preds = (torch.sigmoid(logits) > 0.5).int()
                elif self.task_type == "binary":
                    preds = (torch.sigmoid(logits) > 0.5).int()
                else:
                    preds = logits.argmax(dim=1)

                all_preds.append(preds.cpu())
                all_targets.append(y)

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()

        if self.task_type == "multilabel":
            # Multi-label: compute per-class confusion matrices
            cms = []
            for i in range(self.num_classes):
                cm = calculate_confusion_matrix(targets[:, i], preds[:, i], normalize=normalize)
                cms.append(cm)
            return np.array(cms)
        else:
            return calculate_confusion_matrix(targets, preds, normalize=normalize)

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: Optional[List[str]] = None,
        normalize: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot confusion matrix."""
        class_names = class_names or self.class_names

        if cm.ndim == 3:
            # Multi-class per class
            fig, axes = plt.subplots(1, len(class_names), figsize=(5 * len(class_names), 4))
            for i, (name, cm_i) in enumerate(zip(class_names, cm)):
                sns.heatmap(cm_i, annot=True, fmt=".2f" if normalize else "d",
                           xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"],
                           ax=axes[i], cmap="Blues")
                axes[i].set_title(name)
                axes[i].set_xlabel("Predicted")
                axes[i].set_ylabel("True")
        else:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d",
                       xticklabels=class_names, yticklabels=class_names,
                       ax=ax, cmap="Blues")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion Matrix")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def get_gradcam_heatmaps(
        self,
        dataloader: DataLoader,
        num_samples: int = 10,
        target_class: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Generate Grad-CAM heatmaps for samples."""
        if self.gradcam is None:
            return []

        heatmaps = []
        self.model.eval()

        with torch.enable_grad():
            for x, y in dataloader:
                x = x.to(self.device)
                x.requires_grad_(True)

                for i in range(min(num_samples, x.shape[0])):
                    input_tensor = x[i:i+1]

                    # Get prediction
                    logits = self.model(input_tensor)
                    if target_class is None:
                        target_class = logits.argmax(dim=1).item()

                    # Generate heatmap
                    heatmap = self.gradcam.generate(input_tensor, target_class)

                    heatmaps.append({
                        "image": x[i].cpu().numpy(),
                        "heatmap": heatmap,
                        "true_label": y[i].numpy(),
                        "pred_label": target_class,
                        "class_name": self.class_names[target_class] if target_class < len(self.class_names) else f"class_{target_class}",
                    })

                    num_samples -= 1
                    if num_samples <= 0:
                        break

                if num_samples <= 0:
                    break

        return heatmaps

    def generate_report(
        self,
        dataloader: DataLoader,
        output_dir: str = "results/evaluation",
        compare_enhanced: bool = False,
    ) -> Dict[str, Any]:
        """Generate comprehensive evaluation report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Standard evaluation
        results = self.evaluate(dataloader, return_predictions=True)

        # Raw vs Enhanced comparison
        if compare_enhanced and self.enhancement is not None:
            comparison = self.compare_raw_vs_enhanced(dataloader)
            results["comparison"] = comparison

        # Confusion matrix
        cm = self.get_confusion_matrix(dataloader)
        results["confusion_matrix"] = cm

        # Save metrics
        metrics = results["metrics"]
        self._save_metrics(metrics, output_path / "metrics.json")

        # Plot confusion matrix
        if cm.ndim == 3:
            # Multi-label: plot per class
            for i, name in enumerate(self.class_names):
                self.plot_confusion_matrix(cm[i], [name], save_path=output_path / f"cm_{name}.png")
        else:
            self.plot_confusion_matrix(cm, save_path=output_path / "confusion_matrix.png")

        # Save predictions
        if "predictions" in results:
            pred_df = pd.DataFrame({
                "true": results["targets"].numpy().tolist(),
                "pred": results["predictions"].numpy().tolist(),
                "score": results["scores"].numpy().tolist(),
            })
            pred_df.to_csv(output_path / "predictions.csv", index=False)

        # Generate summary
        summary = self._generate_summary(metrics, output_path)
        results["summary"] = summary

        return results

    def _save_metrics(self, metrics: Dict, path: Path):
        """Save metrics to JSON."""
        import json

        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj

        with open(path, "w") as f:
            json.dump(convert(metrics), f, indent=2)

    def _generate_summary(self, metrics: Dict, output_path: Path) -> str:
        """Generate text summary."""
        lines = [
            "=" * 60,
            "EVALUATION SUMMARY",
            "=" * 60,
            f"Task Type: {self.task_type}",
            f"Num Classes: {self.num_classes}",
            "",
            "OVERALL METRICS:",
            "-" * 40,
        ]

        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not k.startswith("per_class"):
                if k.endswith("_ci"):
                    continue
                lines.append(f"  {k}: {v:.4f}")

        if "per_class" in metrics:
            lines.extend(["", "PER-CLASS METRICS:", "-" * 40])
            for cls_name, cls_metrics in metrics["per_class"].items():
                lines.append(f"  {cls_name}:")
                for mk, mv in cls_metrics.items():
                    lines.append(f"    {mk}: {mv:.4f}")

        summary = "\n".join(lines)
        with open(output_path / "summary.txt", "w") as f:
            f.write(summary)

        return summary


def create_evaluator(
    model: nn.Module,
    class_names: List[str],
    task_type: str = "multilabel",
    device: str = "auto",
    enhancement_config: Optional[PipelineConfig] = None,
) -> BaseEvaluator:
    """Factory function to create evaluator."""
    return BaseEvaluator(model, class_names, task_type, device, enhancement_config)