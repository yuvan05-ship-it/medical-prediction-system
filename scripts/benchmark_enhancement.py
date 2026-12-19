#!/usr/bin/env python
"""
Enhancement Benchmark Script.

Evaluates all denoising methods on standard noise types:
- Gaussian (σ=15, 25)
- Poisson
- Speckle

With np.random.seed(42) for reproducibility.
Outputs comparison table: DnCNN/U-Net vs Gaussian/Median/Bilateral/NLM
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from medical_prediction_system.enhancement.evaluation import run_enhancement_benchmark


def main():
    parser = argparse.ArgumentParser(description="Run enhancement benchmark")
    parser.add_argument("--clean-dir", type=str, default="data/raw/chest_xray",
                        help="Directory with clean images")
    parser.add_argument("--n-images", type=int, default=100,
                        help="Number of images to test")
    parser.add_argument("--dncnn-path", type=str, default=None,
                        help="Path to trained DnCNN weights")
    parser.add_argument("--unet-path", type=str, default=None,
                        help="Path to trained U-Net weights")
    parser.add_argument("--output-csv", type=str, default="results/enhancement_benchmark.csv",
                        help="Output CSV path")
    parser.add_argument("--nlm-h", type=float, default=None,
                        help="NLM h parameter (None = auto-tune on 20 images)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Set seeds for reproducibility
    np.random.seed(args.seed)

    # Create output directory
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Enhancement Benchmark")
    print("=" * 60)
    print(f"Clean images: {args.clean_dir}")
    print(f"Number of images: {args.n_images}")
    print(f"NLM h: {args.nlm_h if args.nlm_h else 'auto-tune on 20 images'}")
    print(f"DnCNN: {args.dncnn_path or 'not provided'}")
    print(f"U-Net: {args.unet_path or 'not provided'}")
    print(f"Output: {args.output_csv}")
    print(f"Seed: {args.seed}")
    print("=" * 60)

    # Run benchmark
    df = run_enhancement_benchmark(
        clean_dir=args.clean_dir,
        n_images=args.n_images,
        nlm_h=args.nlm_h,
        dncnn_path=args.dncnn_path,
        unet_path=args.unet_path,
        output_csv=args.output_csv,
    )

    # Print summary table
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 80)

    # Pivot table for easy reading
    pivot = df.pivot_table(
        index="method",
        columns="noise_type",
        values=["psnr_mean", "ssim_mean"],
        aggfunc="first"
    )

    print("\nPSNR (dB):")
    psnr_pivot = pivot["psnr_mean"].round(2)
    print(psnr_pivot.to_string())

    print("\nSSIM:")
    ssim_pivot = pivot["ssim_mean"].round(4)
    print(ssim_pivot.to_string())

    # Best method per noise type
    print("\n" + "-" * 80)
    print("BEST METHOD PER NOISE TYPE (by PSNR):")
    print("-" * 80)
    for noise_type in df["noise_type"].unique():
        subset = df[df["noise_type"] == noise_type]
        best = subset.loc[subset["psnr_mean"].idxmax()]
        print(f"  {noise_type}: {best['method']} (PSNR={best['psnr_mean']:.2f}, SSIM={best['ssim_mean']:.4f})")

    print(f"\nFull results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()