#!/usr/bin/env python
"""
Chest X-ray Training Script.

Trains multi-label pathology classifier on CheXpert/ChestX-ray14.
Supports training on raw and enhanced images for comparison.
"""

import argparse
import sys
from pathlib import Path

import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from medical_prediction_system.modules.chest_xray.trainer import (
    train_chest_xray,
    train_chest_xray_comparison,
)
from medical_prediction_system.enhancement.pipeline import PipelineConfig


def main():
    parser = argparse.ArgumentParser(description="Train Chest X-ray pathology classifier")
    parser.add_argument("--mode", type=str, choices=["raw", "enhanced", "comparison"], default="comparison",
                        help="Training mode: raw, enhanced, or comparison (both)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to pretrained model (for evaluation)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate, don't train")
    parser.add_argument("--output-dir", type=str, default="results/chest_xray",
                        help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    torch.manual_seed(args.seed)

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

    if args.eval_only:
        if args.model_path is None:
            print("Error: --model-path required for evaluation")
            sys.exit(1)

        from medical_prediction_system.modules.chest_xray.evaluator import evaluate_chest_xray
        results = evaluate_chest_xray(
            model_path=args.model_path,
            use_enhancement=args.mode == "enhanced",
            enhancement_config=enh_config if args.mode == "enhanced" else None,
            output_dir=args.output_dir,
        )
        print("Evaluation complete!")

    elif args.mode == "comparison":
        print("=" * 60)
        print("Training Chest X-ray Classifier (Comparison Mode)")
        print("=" * 60)
        paths = train_chest_xray_comparison(
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(f"\nRaw model: {paths['raw']}")
        print(f"Enhanced model: {paths['enhanced']}")

    elif args.mode == "raw":
        print("=" * 60)
        print("Training on RAW images")
        print("=" * 60)
        path = train_chest_xray(
            use_enhancement=False,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(f"\nModel saved to: {path}")

    elif args.mode == "enhanced":
        print("=" * 60)
        print("Training on ENHANCED images")
        print("=" * 60)
        path = train_chest_xray(
            use_enhancement=True,
            enhancement_config=enh_config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(f"\nModel saved to: {path}")


if __name__ == "__main__":
    main()