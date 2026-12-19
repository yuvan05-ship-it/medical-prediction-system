#!/usr/bin/env python
"""
Synthetic Data Generation Script.

Generates noisy/clean image pairs for denoising training.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from medical_prediction_system.enhancement.synthetic_data.generator import create_synthetic_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic noisy/clean pairs")
    parser.add_argument("--source-dir", type=str, default="data/raw/chest_xray",
                        help="Directory with clean images")
    parser.add_argument("--output-dir", type=str, default="data/synthetic",
                        help="Output directory")
    parser.add_argument("--num-samples", type=int, default=10000,
                        help="Total number of pairs to generate")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224],
                        help="Target image size (H W)")
    parser.add_argument("--noise-types", type=str, nargs="+",
                        default=["gaussian", "poisson", "speckle", "rician", "mixed"],
                        help="Noise types to include")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    print("=" * 60)
    print("Synthetic Data Generation")
    print("=" * 60)
    print(f"Source: {args.source_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Samples: {args.num_samples}")
    print(f"Image size: {args.image_size}")
    print(f"Noise types: {args.noise_types}")
    print(f"Seed: {args.seed}")
    print("=" * 60)

    saved_files = create_synthetic_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        image_size=tuple(args.image_size),
        noise_types=args.noise_types,
        seed=args.seed,
    )

    print("\nGeneration complete!")
    for split, files in saved_files.items():
        print(f"  {split}: {len(files)} pairs")


if __name__ == "__main__":
    main()