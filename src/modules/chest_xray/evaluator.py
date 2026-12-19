"""
Chest X-ray Evaluator.

Comprehensive evaluation with per-pathology metrics and comparison tables.
"""

from typing import Optional, Dict, Any, List
from pathlib import Path
import pandas as pd
import torch

from medical_prediction_system.modules.base.evaluator import BaseEvaluator, create_evaluator
from medical_prediction_system.modules.chest_xray.dataset import create_chest_xray_dataloaders
from medical_prediction_system.modules.chest_xray.model import create_chest_xray_classifier
from medical_prediction_system.enhancement.pipeline import PipelineConfig


class ChestXrayEvaluator(BaseEvaluator):
    """Chest X-ray specific evaluator."""

    def __init__(
        self,
        model_path: str,
        class_names: Optional[List[str]] = None,
        enhancement_config: Optional[PipelineConfig] = None,
        device: str = "auto",
    ):
        # Load model
        model = create_chest_xray_classifier()
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)

        if class_names is None:
            class_names = model.get_pathology_names()

        super().__init__(
            model=model,
            class_names=class_names,
            task_type="multilabel",
            device=device,
            enhancement_config=enhancement_config,
        )

    def generate_comparison_table(
        self,
        raw_results: Dict[str, Any],
        enhanced_results: Dict[str, Any],
    ) -> pd.DataFrame:
        """Generate comparison table: Raw vs Enhanced."""
        rows = []

        for pathology in self.class_names:
            raw_metrics = raw_results.get("per_class", {}).get(pathology, {})
            enh_metrics = enhanced_results.get("per_class", {}).get(pathology, {})

            row = {
                "Pathology": pathology,
                # Raw
                "Raw_Precision": raw_metrics.get("precision", 0),
                "Raw_Recall": raw_metrics.get("recall", 0),
                "Raw_F1": raw_metrics.get("f1", 0),
                "Raw_AUC": raw_metrics.get("auc_roc", 0),
                # Enhanced
                "Enh_Precision": enh_metrics.get("precision", 0),
                "Enh_Recall": enh_metrics.get("recall", 0),
                "Enh_F1": enh_metrics.get("f1", 0),
                "Enh_AUC": enh_metrics.get("auc_roc", 0),
                # Delta
                "Δ_Precision": enh_metrics.get("precision", 0) - raw_metrics.get("precision", 0),
                "Δ_Recall": enh_metrics.get("recall", 0) - raw_metrics.get("recall", 0),
                "Δ_F1": enh_metrics.get("f1", 0) - raw_metrics.get("f1", 0),
                "Δ_AUC": enh_metrics.get("auc_roc", 0) - raw_metrics.get("auc_roc", 0),
            }
            rows.append(row)

        df = pd.DataFrame(rows)

        # Add overall row
        overall_raw = {k: v for k, v in raw_results.items() if not k.startswith("per_class")}
        overall_enh = {k: v for k, v in enhanced_results.items() if not k.startswith("per_class")}

        overall_row = {
            "Pathology": "OVERALL (macro)",
            "Raw_Precision": overall_raw.get("f1_macro", 0),  # Using F1 macro as proxy
            "Raw_Recall": overall_raw.get("f1_macro", 0),
            "Raw_F1": overall_raw.get("f1_macro", 0),
            "Raw_AUC": overall_raw.get("auc_roc", 0),
            "Enh_Precision": overall_enh.get("f1_macro", 0),
            "Enh_Recall": overall_enh.get("f1_macro", 0),
            "Enh_F1": overall_enh.get("f1_macro", 0),
            "Enh_AUC": overall_enh.get("auc_roc", 0),
            "Δ_Precision": overall_enh.get("f1_macro", 0) - overall_raw.get("f1_macro", 0),
            "Δ_Recall": overall_enh.get("f1_macro", 0) - overall_raw.get("f1_macro", 0),
            "Δ_F1": overall_enh.get("f1_macro", 0) - overall_raw.get("f1_macro", 0),
            "Δ_AUC": overall_enh.get("auc_roc", 0) - overall_raw.get("auc_roc", 0),
        }
        df = pd.concat([df, pd.DataFrame([overall_row])], ignore_index=True)

        return df


def evaluate_chest_xray(
    model_path: str,
    use_enhancement: bool = False,
    enhancement_config: Optional[PipelineConfig] = None,
    output_dir: str = "results/chest_xray",
    compare_enhanced: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate chest X-ray classifier.

    Args:
        model_path: Path to trained model
        use_enhancement: Evaluate on enhanced images
        enhancement_config: Enhancement pipeline config
        output_dir: Output directory for results
        compare_enhanced: Also evaluate on enhanced for comparison

    Returns:
        Evaluation results
    """
    import torch

    # Create evaluator
    evaluator = ChestXrayEvaluator(
        model_path=model_path,
        enhancement_config=enhancement_config,
    )

    # Create test dataloader
    dataloaders = create_chest_xray_dataloaders(
        batch_size=32,
        use_enhancement=False,  # We'll apply enhancement in evaluator
    )

    # Evaluate
    if compare_enhanced and enhancement_config:
        print("Evaluating on RAW images...")
        raw_results = evaluator.evaluate(dataloaders["test"], use_enhancement=False)

        print("Evaluating on ENHANCED images...")
        enhanced_results = evaluator.evaluate(dataloaders["test"], use_enhancement=True)

        # Comparison table
        comparison_df = evaluator.generate_comparison_table(raw_results, enhanced_results)

        # Save
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(output_path / "comparison_raw_vs_enhanced.csv", index=False)

        print("\nComparison Table (Raw vs Enhanced):")
        print(comparison_df.to_string(index=False))

        return {
            "raw": raw_results,
            "enhanced": enhanced_results,
            "comparison": comparison_df,
        }
    else:
        results = evaluator.evaluate(
            dataloaders["test"],
            use_enhancement=use_enhancement,
        )
        return results


def evaluate_chest_xray_models(
    raw_model_path: str,
    enhanced_model_path: str,
    output_dir: str = "results/chest_xray",
) -> pd.DataFrame:
    """
    Compare two models: one trained on raw, one on enhanced.

    Returns:
        Comparison DataFrame
    """
    import torch
    from medical_prediction_system.modules.chest_xray.dataset import create_chest_xray_dataloaders

    # Load both models
    raw_model = create_chest_xray_classifier()
    raw_model.load_state_dict(torch.load(raw_model_path, map_location="cpu"))

    enhanced_model = create_chest_xray_classifier()
    enhanced_model.load_state_dict(torch.load(enhanced_model_path, map_location="cpu"))

    class_names = raw_model.get_pathology_names()

    # Create evaluators
    raw_evaluator = create_evaluator(raw_model, class_names, task_type="multilabel")
    enh_evaluator = create_evaluator(enhanced_model, class_names, task_type="multilabel")

    # Test dataloader (raw images)
    dataloaders = create_chest_xray_dataloaders(batch_size=32, use_enhancement=False)

    # Evaluate both
    raw_results = raw_evaluator.evaluate(dataloaders["test"])
    enh_results = enh_evaluator.evaluate(dataloaders["test"])

    # Generate comparison
    comparison_rows = []
    for pathology in class_names:
        raw_cls = raw_results.get("per_class", {}).get(pathology, {})
        enh_cls = enh_results.get("per_class", {}).get(pathology, {})

        comparison_rows.append({
            "Pathology": pathology,
            "Raw_F1": raw_cls.get("f1", 0),
            "Raw_AUC": raw_cls.get("auc_roc", 0),
            "Enh_F1": enh_cls.get("f1", 0),
            "Enh_AUC": enh_cls.get("auc_roc", 0),
            "Δ_F1": enh_cls.get("f1", 0) - raw_cls.get("f1", 0),
            "Δ_AUC": enh_cls.get("auc_roc", 0) - raw_cls.get("auc_roc", 0),
        })

    df = pd.DataFrame(comparison_rows)

    # Overall
    comparison_rows.append({
        "Pathology": "OVERALL",
        "Raw_F1": raw_results.get("f1_macro", 0),
        "Raw_AUC": raw_results.get("auc_roc", 0),
        "Enh_F1": enh_results.get("f1_macro", 0),
        "Enh_AUC": enh_results.get("auc_roc", 0),
        "Δ_F1": enh_results.get("f1_macro", 0) - raw_results.get("f1_macro", 0),
        "Δ_AUC": enh_results.get("auc_roc", 0) - raw_results.get("auc_roc", 0),
    })

    df = pd.DataFrame(comparison_rows)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path / "model_comparison.csv", index=False)

    print("\nModel Comparison (Raw-trained vs Enhanced-trained):")
    print(df.to_string(index=False))

    return df