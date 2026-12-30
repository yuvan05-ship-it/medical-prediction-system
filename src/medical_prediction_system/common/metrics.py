"""
Metrics for image quality (PSNR, SSIM) and classification (Accuracy, F1, AUC, etc.).
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


# =============================================================================
# Image Quality Metrics
# =============================================================================

def calculate_psnr(
    img1: Union[np.ndarray, torch.Tensor],
    img2: Union[np.ndarray, torch.Tensor],
    data_range: float = 255.0,
    reduction: str = "mean",
) -> Union[float, np.ndarray]:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR).

    Args:
        img1: Reference image (clean)
        img2: Distorted image (enhanced/noisy)
        data_range: Maximum possible pixel value (255 for uint8, 1.0 for normalized)
        reduction: 'mean', 'none', or 'sum'

    Returns:
        PSNR value(s) in dB
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()

    # Handle batch dimension
    if img1.ndim == 4:  # (B, C, H, W) or (B, H, W, C)
        psnr_values = []
        for i in range(img1.shape[0]):
            p = sk_psnr(img1[i], img2[i], data_range=data_range)
            psnr_values.append(p)
        psnr_values = np.array(psnr_values)
    else:
        psnr_values = sk_psnr(img1, img2, data_range=data_range)

    if reduction == "mean":
        return float(np.mean(psnr_values))
    elif reduction == "sum":
        return float(np.sum(psnr_values))
    return psnr_values


def calculate_ssim(
    img1: Union[np.ndarray, torch.Tensor],
    img2: Union[np.ndarray, torch.Tensor],
    data_range: float = 255.0,
    channel_axis: Optional[int] = None,
    reduction: str = "mean",
) -> Union[float, np.ndarray]:
    """
    Calculate Structural Similarity Index (SSIM).

    Args:
        img1: Reference image
        img2: Distorted image
        data_range: Maximum possible pixel value
        channel_axis: Axis for color channels (None for grayscale)
        reduction: 'mean', 'none', or 'sum'

    Returns:
        SSIM value(s) in [0, 1]
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()

    # Determine channel axis
    if channel_axis is None:
        if img1.ndim == 4:
            channel_axis = 1 if img1.shape[1] in [1, 3] else -1
        elif img1.ndim == 3:
            channel_axis = 0 if img1.shape[0] in [1, 3] else -1

    if img1.ndim == 4:  # Batch
        ssim_values = []
        for i in range(img1.shape[0]):
            s = sk_ssim(img1[i], img2[i], data_range=data_range, channel_axis=channel_axis)
            ssim_values.append(s)
        ssim_values = np.array(ssim_values)
    else:
        ssim_values = sk_ssim(img1, img2, data_range=data_range, channel_axis=channel_axis)

    if reduction == "mean":
        return float(np.mean(ssim_values))
    elif reduction == "sum":
        return float(np.sum(ssim_values))
    return ssim_values


def calculate_lpips(
    img1: Union[np.ndarray, torch.Tensor],
    img2: Union[np.ndarray, torch.Tensor],
    net: str = "alex",
    device: str = "cpu",
) -> float:
    """
    Calculate Learned Perceptual Image Patch Similarity (LPIPS).

    Args:
        img1: Reference image (normalized to [-1, 1])
        img2: Distorted image (normalized to [-1, 1])
        net: Feature network ('alex', 'vgg', 'squeeze')
        device: Computation device

    Returns:
        LPIPS distance (lower is better)
    """
    if not LPIPS_AVAILABLE:
        raise ImportError("lpips not installed. Install with: pip install lpips")

    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1).float()
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2).float()

    # Ensure correct shape: (B, C, H, W) in [-1, 1]
    if img1.ndim == 3:
        img1 = img1.unsqueeze(0)
    if img2.ndim == 3:
        img2 = img2.unsqueeze(0)

    # Convert to [-1, 1] if in [0, 1] or [0, 255]
    if img1.max() > 1.0:
        img1 = img1 / 127.5 - 1.0
    if img2.max() > 1.0:
        img2 = img2 / 127.5 - 1.0

    loss_fn = lpips.LPIPS(net=net).to(device)
    img1 = img1.to(device)
    img2 = img2.to(device)

    with torch.no_grad():
        distance = loss_fn(img1, img2)

    return float(distance.mean().item())


def calculate_mse(
    img1: Union[np.ndarray, torch.Tensor],
    img2: Union[np.ndarray, torch.Tensor],
) -> float:
    """Calculate Mean Squared Error."""
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    return float(np.mean((img1 - img2) ** 2))


def calculate_mae(
    img1: Union[np.ndarray, torch.Tensor],
    img2: Union[np.ndarray, torch.Tensor],
) -> float:
    """Calculate Mean Absolute Error."""
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    return float(np.mean(np.abs(img1 - img2)))


# =============================================================================
# Classification Metrics
# =============================================================================

def calculate_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: bool = True,
) -> float:
    """Calculate accuracy score."""
    return accuracy_score(y_true, y_pred, normalize=normalize)


def calculate_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "macro",
    zero_division: float = 0.0,
) -> float:
    """Calculate F1 score."""
    return f1_score(y_true, y_pred, average=average, zero_division=zero_division)


def calculate_auc_roc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    average: str = "macro",
    multi_class: str = "ovr",
) -> float:
    """Calculate AUC-ROC."""
    try:
        return roc_auc_score(y_true, y_score, average=average, multi_class=multi_class)
    except ValueError:
        return 0.0


def calculate_auc_pr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    average: str = "macro",
) -> float:
    """Calculate AUC-PR (Average Precision)."""
    try:
        return average_precision_score(y_true, y_score, average=average)
    except ValueError:
        return 0.0


def calculate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[int]] = None,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """Calculate confusion matrix."""
    return confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)


def calculate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None,
    output_dict: bool = True,
) -> Union[str, Dict]:
    """Generate classification report."""
    return classification_report(
        y_true, y_pred, target_names=target_names, output_dict=output_dict, zero_division=0
    )


def calculate_cohen_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: Optional[str] = None,
) -> float:
    """Calculate Cohen's Kappa (useful for ordinal classification)."""
    return cohen_kappa_score(y_true, y_pred, weights=weights)


def calculate_matthews_corrcoef(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Matthews Correlation Coefficient."""
    return matthews_corrcoef(y_true, y_pred)


def calculate_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate balanced accuracy."""
    return balanced_accuracy_score(y_true, y_pred)


def calculate_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Calculate per-class metrics.

    Returns:
        Dictionary with per-class metrics
    """
    if y_true.ndim == 2:
        n_classes = y_true.shape[1]
    else:
        n_classes = len(np.unique(y_true)) if class_names is None else len(class_names)

    try:
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
    except ValueError:
        precision = np.zeros(n_classes)
        recall = np.zeros(n_classes)
        f1 = np.zeros(n_classes)
        support = np.zeros(n_classes, dtype=int)

    results = {}
    for i in range(n_classes):
        name = class_names[i] if class_names and i < len(class_names) else f"class_{i}"
        results[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

        if y_score is not None and y_score.ndim == 2 and i < y_score.shape[1]:
            try:
                results[name]["auc_roc"] = float(
                    roc_auc_score((y_true == i).astype(int), y_score[:, i])
                )
                results[name]["auc_pr"] = float(
                    average_precision_score((y_true == i).astype(int), y_score[:, i])
                )
            except ValueError:
                results[name]["auc_roc"] = 0.0
                results[name]["auc_pr"] = 0.0

    return results


def calculate_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    class_names: Optional[List[str]] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Calculate metrics for multi-label classification.

    Args:
        y_true: Binary matrix (n_samples, n_classes)
        y_pred: Binary predictions (n_samples, n_classes)
        y_score: Prediction scores (n_samples, n_classes)
        class_names: List of class names
        threshold: Threshold for converting scores to predictions

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Sample-based metrics (per sample, then average)
    try:
        metrics["accuracy_samples"] = float(accuracy_score(y_true, y_pred))
    except ValueError:
        metrics["accuracy_samples"] = 0.0
    try:
        metrics["f1_samples"] = float(f1_score(y_true, y_pred, average="samples", zero_division=0))
    except ValueError:
        metrics["f1_samples"] = 0.0
    try:
        prfs = precision_recall_fscore_support(y_true, y_pred, average="samples", zero_division=0)
        metrics["precision_samples"] = float(prfs[0])
        metrics["recall_samples"] = float(prfs[1])
    except ValueError:
        metrics["precision_samples"] = 0.0
        metrics["recall_samples"] = 0.0

    # Class-based metrics (per class, then average)
    try:
        metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except ValueError:
        metrics["f1_macro"] = 0.0
    try:
        metrics["f1_micro"] = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    except ValueError:
        metrics["f1_micro"] = 0.0
    try:
        metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    except ValueError:
        metrics["f1_weighted"] = 0.0

    # AUC metrics
    try:
        metrics["auc_roc_macro"] = roc_auc_score(y_true, y_score, average="macro")
        metrics["auc_roc_micro"] = roc_auc_score(y_true, y_score, average="micro")
        metrics["auc_pr_macro"] = average_precision_score(y_true, y_score, average="macro")
        metrics["auc_pr_micro"] = average_precision_score(y_true, y_score, average="micro")
    except ValueError:
        metrics["auc_roc_macro"] = 0.0
        metrics["auc_roc_micro"] = 0.0
        metrics["auc_pr_macro"] = 0.0
        metrics["auc_pr_micro"] = 0.0

    # Hamming loss (fraction of wrong labels)
    metrics["hamming_loss"] = np.mean(y_true != y_pred)

    # Subset accuracy (exact match)
    metrics["subset_accuracy"] = np.mean(np.all(y_true == y_pred, axis=1))

    return metrics


def bootstrap_confidence_interval(
    metric_fn,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Calculate bootstrap confidence interval for a metric.

    Returns:
        (lower_bound, upper_bound)
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    values = []

    for _ in range(n_bootstrap):
        indices = rng.choice(n_samples, n_samples, replace=True)
        if y_score is not None:
            val = metric_fn(y_true[indices], y_pred[indices], y_score[indices])
        else:
            val = metric_fn(y_true[indices], y_pred[indices])
        values.append(val)

    alpha = (1 - confidence) / 2
    lower = np.percentile(values, alpha * 100)
    upper = np.percentile(values, (1 - alpha) * 100)

    return float(lower), float(upper)


# =============================================================================
# Metrics Tracker for Training
# =============================================================================

class MetricsTracker:
    """
    Track and compute metrics during training/evaluation.
    """

    def __init__(
        self,
        task_type: str = "multiclass",  # multiclass, multilabel, binary
        num_classes: int = 2,
        class_names: Optional[List[str]] = None,
        compute_per_class: bool = True,
        compute_ci: bool = False,
        n_bootstrap: int = 1000,
    ):
        self.task_type = task_type
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.compute_per_class = compute_per_class
        self.compute_ci = compute_ci
        self.n_bootstrap = n_bootstrap

        self.reset()

    def reset(self):
        """Reset accumulated predictions."""
        self.y_true_list = []
        self.y_pred_list = []
        self.y_score_list = []

    def update(
        self,
        y_true: Union[np.ndarray, torch.Tensor],
        y_pred: Union[np.ndarray, torch.Tensor],
        y_score: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ):
        """Accumulate batch predictions."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().float().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.detach().cpu().float().numpy()
        if y_score is not None and isinstance(y_score, torch.Tensor):
            y_score = y_score.detach().cpu().float().numpy()

        self.y_true_list.append(y_true)
        self.y_pred_list.append(y_pred)
        if y_score is not None:
            self.y_score_list.append(y_score)

    def compute(self) -> Dict[str, float]:
        """Compute all metrics from accumulated predictions."""
        if not self.y_true_list:
            return {}

        y_true = np.concatenate(self.y_true_list, axis=0).astype(int)
        y_pred = np.concatenate(self.y_pred_list, axis=0).astype(int)
        y_score = np.concatenate(self.y_score_list, axis=0) if self.y_score_list else None

        # CheXpert uncertain labels (-1) are treated as negative for metric computation
        if self.task_type == "multilabel":
            y_true = np.where(y_true == -1, 0, y_true)

        metrics = {}

        if self.task_type == "multilabel":
            metrics = calculate_multilabel_metrics(
                y_true, y_pred, y_score, self.class_names
            )
        elif self.task_type == "binary":
            metrics["accuracy"] = calculate_accuracy(y_true, y_pred)
            metrics["f1"] = calculate_f1(y_true, y_pred, average="binary")
            metrics["precision"] = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)[0]
            metrics["recall"] = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)[1]
            if y_score is not None:
                metrics["auc_roc"] = calculate_auc_roc(y_true, y_score)
                metrics["auc_pr"] = calculate_auc_pr(y_true, y_score)
        else:  # multiclass
            metrics["accuracy"] = calculate_accuracy(y_true, y_pred)
            metrics["balanced_accuracy"] = calculate_balanced_accuracy(y_true, y_pred)
            metrics["f1_macro"] = calculate_f1(y_true, y_pred, average="macro")
            metrics["f1_weighted"] = calculate_f1(y_true, y_pred, average="weighted")
            metrics["f1_micro"] = calculate_f1(y_true, y_pred, average="micro")
            metrics["cohen_kappa"] = calculate_cohen_kappa(y_true, y_pred)
            metrics["matthews_corrcoef"] = calculate_matthews_corrcoef(y_true, y_pred)
            if y_score is not None:
                metrics["auc_roc"] = calculate_auc_roc(y_true, y_score, average="macro", multi_class="ovr")
                metrics["auc_pr"] = calculate_auc_pr(y_true, y_score, average="macro")

        # Per-class metrics
        if self.compute_per_class and y_score is not None:
            per_class = calculate_per_class_metrics(
                y_true, y_pred, y_score, self.class_names
            )
            metrics["per_class"] = per_class

        # Confusion matrix (per-label for multilabel tasks)
        if self.task_type == "multilabel" and y_true.ndim == 2:
            cm = {}
            names = self.class_names or [str(i) for i in range(y_true.shape[1])]
            for i, name in enumerate(names):
                if i < y_true.shape[1]:
                    cm[name] = confusion_matrix(y_true[:, i], y_pred[:, i]).tolist()
            metrics["confusion_matrix"] = cm
        else:
            metrics["confusion_matrix"] = calculate_confusion_matrix(y_true, y_pred).tolist()

        # Bootstrap CI
        if self.compute_ci and y_score is not None:
            for metric_name in ["accuracy", "f1_macro", "auc_roc"]:
                if metric_name in metrics:
                    def mfn(t, p, s):
                        if metric_name == "accuracy":
                            return calculate_accuracy(t, p)
                        elif metric_name == "f1_macro":
                            return calculate_f1(t, p, average="macro")
                        elif metric_name == "auc_roc":
                            return calculate_auc_roc(t, s, average="macro")
                        return 0.0

                    ci = bootstrap_confidence_interval(
                        mfn, y_true, y_pred, y_score, self.n_bootstrap
                    )
                    metrics[f"{metric_name}_ci"] = ci

        return metrics

    def get_predictions(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Get concatenated predictions."""
        y_true = np.concatenate(self.y_true_list, axis=0) if self.y_true_list else np.array([])
        y_pred = np.concatenate(self.y_pred_list, axis=0) if self.y_pred_list else np.array([])
        y_score = np.concatenate(self.y_score_list, axis=0) if self.y_score_list else None
        return y_true, y_pred, y_score


def calculate_metrics(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    y_score: Optional[Union[np.ndarray, torch.Tensor]] = None,
    task_type: str = "multiclass",
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Convenience function to calculate all relevant metrics at once.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_score: Prediction scores/probabilities (optional)
        task_type: 'multiclass', 'multilabel', or 'binary'
        num_classes: Number of classes
        class_names: List of class names

    Returns:
        Dictionary of metric names to values
    """
    tracker = MetricsTracker(
        task_type=task_type,
        num_classes=num_classes,
        class_names=class_names,
        compute_per_class=True,
        compute_ci=False,
    )
    tracker.update(y_true, y_pred, y_score)
    return tracker.compute()