"""
Enhancement Evaluation Module.

Computes PSNR, SSIM, LPIPS for enhanced images.
Compares multiple denoising methods in a unified table.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
from tqdm import tqdm
import pandas as pd

from medical_prediction_system.common.metrics import (
    calculate_psnr,
    calculate_ssim,
    calculate_lpips,
    calculate_mse,
    calculate_mae,
)
from medical_prediction_system.enhancement.denoising.nlm import NLMDenoiser, NLMConfig
from medical_prediction_system.enhancement.denoising.dncnn import DnCNN, create_dncnn
from medical_prediction_system.enhancement.denoising.unet import create_unet, UNetDenoiser
from medical_prediction_system.enhancement.contrast.clahe import CLAHEEnhancer, CLAHEConfig
from medical_prediction_system.enhancement.sharpening.unsharp import UnsharpMasking, UnsharpConfig
from medical_prediction_system.enhancement.synthetic_data.noise_models import (
    get_noise_model,
    EVAL_NOISE_CONFIGS,
)


@dataclass
class DenoisingMethod:
    """Configuration for a denoising method."""
    name: str
    function: Callable
    params: Dict = field(default_factory=dict)
    is_learned: bool = False
    model_path: Optional[str] = None


class EnhancementEvaluator:
    """
    Evaluate enhancement pipeline and individual components.

    Metrics: PSNR, SSIM, LPIPS, MSE, MAE
    """

    def __init__(
        self,
        device: str = "auto",
        data_range: float = 255.0,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.data_range = data_range
        self._methods = {}
        self._init_traditional_methods()

    def _init_traditional_methods(self):
        """Initialize traditional (non-learned) denoising methods."""

        # Gaussian Blur
        def gaussian_denoise(img, kernel_size=5, sigma=1.0):
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            denoised = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
            return denoised.astype(np.float32) / 255.0 if img.max() <= 1.0 else denoised

        # Median Filter
        def median_denoise(img, kernel_size=5):
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            denoised = cv2.medianBlur(img, kernel_size)
            return denoised.astype(np.float32) / 255.0 if img.max() <= 1.0 else denoised

        # Bilateral Filter
        def bilateral_denoise(img, d=9, sigma_color=75, sigma_space=75):
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            denoised = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
            return denoised.astype(np.float32) / 255.0 if img.max() <= 1.0 else denoised

        # NLM
        nlm_denoiser = NLMDenoiser(NLMConfig(h=10.0))  # Will be tuned

        self._methods = {
            "gaussian": DenoisingMethod("Gaussian Blur", gaussian_denoise, {"kernel_size": 5, "sigma": 1.0}),
            "median": DenoisingMethod("Median Filter", median_denoise, {"kernel_size": 5}),
            "bilateral": DenoisingMethod("Bilateral Filter", bilateral_denoise, {"d": 9, "sigma_color": 75, "sigma_space": 75}),
            "nlm": DenoisingMethod("NLM", nlm_denoiser.denoise, {}),
        }

    def register_learned_model(
        self,
        name: str,
        model: torch.nn.Module,
        model_path: Optional[str] = None,
    ):
        """Register a learned denoising model."""
        model.eval()
        model.to(self.device)

        def denoise_fn(img):
            if isinstance(img, np.ndarray):
                if img.max() <= 1.0:
                    img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
                else:
                    img_tensor = torch.from_numpy(img / 255.0).float().unsqueeze(0).unsqueeze(0)
            else:
                img_tensor = img

            img_tensor = img_tensor.to(self.device)
            with torch.no_grad():
                output = model(img_tensor)
            return output.squeeze().cpu().numpy()

        self._methods[name] = DenoisingMethod(
            name=name,
            function=denoise_fn,
            is_learned=True,
            model_path=model_path,
        )

    def evaluate_single(
        self,
        clean: np.ndarray,
        enhanced: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate a single enhanced image against clean reference."""
        metrics = {}

        # Ensure same range
        if clean.max() <= 1.0 and enhanced.max() > 1.0:
            enhanced = enhanced / 255.0
        elif clean.max() > 1.0 and enhanced.max() <= 1.0:
            enhanced = enhanced * 255.0

        metrics["psnr"] = calculate_psnr(clean, enhanced, data_range=self.data_range)
        metrics["ssim"] = calculate_ssim(clean, enhanced, data_range=self.data_range)
        metrics["mse"] = calculate_mse(clean, enhanced)
        metrics["mae"] = calculate_mae(clean, enhanced)

        try:
            metrics["lpips"] = calculate_lpips(clean, enhanced, device=str(self.device))
        except Exception:
            metrics["lpips"] = float("nan")

        return metrics

    def evaluate_method(
        self,
        method_name: str,
        clean_images: List[np.ndarray],
        noisy_images: List[np.ndarray],
        **method_params
    ) -> Dict[str, float]:
        """Evaluate a denoising method on a set of images."""
        method = self._methods[method_name]

        psnr_vals = []
        ssim_vals = []
        mse_vals = []
        mae_vals = []
        lpips_vals = []

        for clean, noisy in tqdm(zip(clean_images, noisy_images), total=len(clean_images), desc=f"Evaluating {method_name}"):
            # Apply denoising
            if method.is_learned:
                denoised = method.function(noisy)
            else:
                denoised = method.function(noisy, **method_params)

            # Evaluate
            metrics = self.evaluate_single(clean, denoised)
            psnr_vals.append(metrics["psnr"])
            ssim_vals.append(metrics["ssim"])
            mse_vals.append(metrics["mse"])
            mae_vals.append(metrics["mae"])
            if not np.isnan(metrics["lpips"]):
                lpips_vals.append(metrics["lpips"])

        return {
            "method": method.name,
            "psnr_mean": np.mean(psnr_vals),
            "psnr_std": np.std(psnr_vals),
            "ssim_mean": np.mean(ssim_vals),
            "ssim_std": np.std(ssim_vals),
            "mse_mean": np.mean(mse_vals),
            "mse_std": np.std(mse_vals),
            "mae_mean": np.mean(mae_vals),
            "mae_std": np.std(mae_vals),
            "lpips_mean": np.mean(lpips_vals) if lpips_vals else float("nan"),
            "lpips_std": np.std(lpips_vals) if lpips_vals else float("nan"),
            "n_samples": len(clean_images),
        }

    def compare_all_methods(
        self,
        clean_images: List[np.ndarray],
        noisy_images: List[np.ndarray],
        method_params: Optional[Dict[str, Dict]] = None,
    ) -> pd.DataFrame:
        """Compare all registered methods."""
        if method_params is None:
            method_params = {}

        results = []
        for method_name in self._methods:
            params = method_params.get(method_name, {})
            result = self.evaluate_method(method_name, clean_images, noisy_images, **params)
            results.append(result)

        df = pd.DataFrame(results)
        # Sort by PSNR descending
        df = df.sort_values("psnr_mean", ascending=False).reset_index(drop=True)
        return df

    def tune_nlm_h(
        self,
        clean_images: List[np.ndarray],
        noisy_images: List[np.ndarray],
        h_range: Tuple[float, float] = (5.0, 30.0),
        n_trials: int = 10,
    ) -> float:
        """
        Tune NLM h parameter on a validation set.

        Returns optimal h value.
        """
        best_h = 10.0
        best_psnr = -1.0

        for h in np.linspace(h_range[0], h_range[1], n_trials):
            nlm = NLMDenoiser(NLMConfig(h=h))
            psnr_vals = []

            for clean, noisy in zip(clean_images, noisy_images):
                denoised = nlm.denoise(noisy, h=h)
                psnr = calculate_psnr(clean, denoised, data_range=self.data_range)
                psnr_vals.append(psnr)

            mean_psnr = np.mean(psnr_vals)
            if mean_psnr > best_psnr:
                best_psnr = mean_psnr
                best_h = h

        print(f"Optimal NLM h: {best_h:.2f} (PSNR: {best_psnr:.2f})")
        return best_h


class PipelineEvaluator:
    """
    Evaluate full enhancement pipeline: Denoise -> CLAHE -> Unsharp.

    Compares raw vs enhanced input for downstream classification.
    """

    def __init__(
        self,
        device: str = "auto",
        nlm_h: float = 10.0,
        clahe_clip_limit: float = 2.0,
        unsharp_amount: float = 1.5,
    ):
        self.device = device
        self.nlm = NLMDenoiser(NLMConfig(h=nlm_h))
        self.clahe = CLAHEEnhancer(CLAHEConfig(clip_limit=clahe_clip_limit))
        self.unsharp = UnsharpMasking(UnsharpConfig(amount=unsharp_amount))

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """Apply full enhancement pipeline."""
        # 1. Denoise
        denoised = self.nlm.denoise(image)
        # 2. CLAHE
        clahe_enhanced = self.clahe.enhance(denoised)
        # 3. Unsharp
        sharpened = self.unsharp.sharpen(clahe_enhanced)
        return sharpened

    def evaluate_pipeline(
        self,
        clean_images: List[np.ndarray],
        noisy_images: List[np.ndarray],
    ) -> Dict[str, float]:
        """Evaluate full pipeline metrics."""
        psnr_vals = []
        ssim_vals = []

        for clean, noisy in tqdm(zip(clean_images, noisy_images), total=len(clean_images), desc="Evaluating pipeline"):
            enhanced = self.enhance(noisy)
            metrics = calculate_psnr(clean, enhanced, data_range=255.0), \
                      calculate_ssim(clean, enhanced, data_range=255.0)
            psnr_vals.append(metrics[0])
            ssim_vals.append(metrics[1])

        return {
            "pipeline_psnr_mean": np.mean(psnr_vals),
            "pipeline_psnr_std": np.std(psnr_vals),
            "pipeline_ssim_mean": np.mean(ssim_vals),
            "pipeline_ssim_std": np.std(ssim_vals),
        }

    def compare_raw_vs_enhanced_classification(
        self,
        classifier,
        clean_images: List[np.ndarray],
        noisy_images: List[np.ndarray],
        labels: List[np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare classifier performance on raw noisy vs enhanced images.

        Returns metrics for both conditions.
        """
        from medical_prediction_system.common.metrics import MetricsTracker

        # Raw noisy
        raw_tracker = MetricsTracker(task_type="multilabel", num_classes=len(labels[0]))
        # Enhanced
        enh_tracker = MetricsTracker(task_type="multilabel", num_classes=len(labels[0]))

        classifier.eval()
        with torch.no_grad():
            for clean, noisy, label in zip(clean_images, noisy_images, labels):
                # Raw
                noisy_tensor = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0) / 255.0
                raw_pred = classifier(noisy_tensor.to(self.device))
                raw_tracker.update(label, (raw_pred > 0.5).int().cpu(), raw_pred.cpu())

                # Enhanced
                enhanced = self.enhance(noisy)
                enh_tensor = torch.from_numpy(enhanced).float().unsqueeze(0).unsqueeze(0) / 255.0
                enh_pred = classifier(enh_tensor.to(self.device))
                enh_tracker.update(label, (enh_pred > 0.5).int().cpu(), enh_pred.cpu())

        return {
            "raw": raw_tracker.compute(),
            "enhanced": enh_tracker.compute(),
        }


def run_enhancement_benchmark(
    clean_dir: str,
    noise_types: Optional[List[str]] = None,
    n_images: int = 100,
    nlm_h: Optional[float] = None,
    dncnn_path: Optional[str] = None,
    unet_path: Optional[str] = None,
    output_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run full enhancement benchmark.

    Loads clean images, adds noise, evaluates all methods.

    Args:
        clean_dir: Directory with clean images
        noise_types: Noise types to test (None = EVAL_NOISE_CONFIGS)
        n_images: Number of images to test
        nlm_h: NLM h parameter (None = auto-tune on first 20)
        dncnn_path: Path to trained DnCNN weights
        unet_path: Path to trained UNet weights
        output_csv: Save results to CSV

    Returns:
        DataFrame with comparison table
    """
    from medical_prediction_system.enhancement.synthetic_data.noise_models import EVAL_NOISE_CONFIGS, get_noise_model

    # Load clean images
    clean_path = Path(clean_dir)
    image_files = list(clean_path.rglob("*.png")) + list(clean_path.rglob("*.jpg"))
    image_files = image_files[:n_images]

    clean_images = []
    for f in tqdm(image_files, desc="Loading images"):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (224, 224))
            clean_images.append(img.astype(np.float32) / 255.0)

    clean_images = np.array(clean_images)

    # Initialize evaluator
    evaluator = EnhancementEvaluator()

    # Register learned models if provided
    if dncnn_path:
        dncnn = create_dncnn()
        dncnn.load_state_dict(torch.load(dncnn_path, map_location=evaluator.device))
        evaluator.register_learned_model("DnCNN", dncnn, dncnn_path)

    if unet_path:
        unet = create_unet()
        unet.load_state_dict(torch.load(unet_path, map_location=evaluator.device))
        evaluator.register_learned_model("U-Net", unet, unet_path)

    # Tune NLM h on first 20 images if not provided
    if nlm_h is None:
        print("Tuning NLM h parameter on 20 images...")
        test_noise = get_noise_model("gaussian", seed=42)
        test_noisy = np.array([test_noise.add_noise(img, sigma=15) for img in clean_images[:20]])
        nlm_h = evaluator.tune_nlm_h(clean_images[:20], test_noisy)
        evaluator._methods["nlm"].params["h"] = nlm_h

    # Run evaluation for each noise type
    all_results = []

    for noise_cfg in (noise_types or EVAL_NOISE_CONFIGS):
        noise_name = noise_cfg["name"]
        noise_params = noise_cfg["params"]
        noise_label = noise_cfg.get("label", noise_name)

        print(f"\nEvaluating on {noise_label}...")
        model = get_noise_model(noise_name, seed=42)
        noisy_images = np.array([model.add_noise(img, **noise_params) for img in clean_images])

        # Compare methods
        df = evaluator.compare_all_methods(clean_images, noisy_images)
        df["noise_type"] = noise_label
        all_results.append(df)

    # Combine results
    combined = pd.concat(all_results, ignore_index=True)

    if output_csv:
        combined.to_csv(output_csv, index=False)
        print(f"Results saved to {output_csv}")

    return combined