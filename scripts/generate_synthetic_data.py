#!/usr/bin/env python
"""
Generate synthetic Chest X-ray dataset for testing the training pipeline.

Creates:
- Synthetic grayscale X-ray-like images (224x224) with random noise/structures
- train.csv with patient IDs, image paths, and 14 CheXpert pathology labels
- Organized under data/raw/chexpert/

Usage:
    python scripts/generate_synthetic_data.py --num-samples 200 --output-dir data/raw/chexpert
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# CheXpert 14 pathology labels
CHEXPERT_LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


def generate_synthetic_xray(index: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic X-ray-like image."""
    # Start with dark background (like X-ray)
    img = np.zeros((224, 224), dtype=np.uint8)

    # Add some random anatomical-looking structures
    n_structures = int(rng.integers(3, 8))
    for _ in range(n_structures):
        cx = int(rng.integers(30, 194))
        cy = int(rng.integers(30, 194))
        radius = int(rng.integers(15, 60))
        intensity = int(rng.integers(50, 200))
        cv2.circle(img, (cx, cy), radius, intensity, -1)

    # Add some rib-like lines
    for _ in range(int(rng.integers(2, 6))):
        x1 = int(rng.integers(0, 224))
        y1 = int(rng.integers(0, 224))
        x2 = int(rng.integers(0, 224))
        y2 = int(rng.integers(0, 224))
        color = int(rng.integers(80, 160))
        cv2.line(img, (x1, y1), (x2, y2), color, 2)

    # Add noise
    noise = rng.normal(0, 15, (224, 224)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Slight blur for realism
    img = cv2.GaussianBlur(img, (3, 3), 0.5)

    return img


def generate_dataset(num_samples: int, output_dir: str, seed: int = 42):
    """Generate synthetic dataset with CSV."""
    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    n_patients = max(10, num_samples // 5)  # ~5 images per patient

    for i in range(num_samples):
        patient_id = f"P{rng.integers(0, n_patients):04d}"
        study_id = f"S{i:04d}"
        image_filename = f"images/patient{patient_id[1:]}/study{study_id[1:]}/image_{i:04d}.png"
        image_path = output_path / image_filename
        image_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate image
        img = generate_synthetic_xray(i, rng)
        cv2.imwrite(str(image_path), img)

        # Generate labels (multi-label, CheXpert style: -1 uncertain, 0 negative, 1 positive)
        labels = {}
        for label in CHEXPERT_LABELS:
            # Most labels are negative, some positive, rare uncertain
            r = rng.random()
            if r < 0.70:
                labels[label] = 0  # Negative
            elif r < 0.90:
                labels[label] = 1  # Positive
            else:
                labels[label] = -1  # Uncertain

        # Ensure at least one positive or "No Finding"
        if all(v == 0 for v in labels.values()):
            labels["No Finding"] = 1

        row = {
            "Path": image_filename,  # Relative to root_dir
            "PatientID": patient_id,
            "StudyID": study_id,
        }
        row.update(labels)
        rows.append(row)

    # Write CSV
    csv_path = output_path / "train.csv"
    fieldnames = ["Path", "PatientID", "StudyID"] + CHEXPERT_LABELS
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {num_samples} synthetic images in {images_dir}")
    print(f"CSV written to {csv_path}")
    print(f"Patients: {n_patients}, Images per patient: ~{num_samples / n_patients:.1f}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Chest X-ray dataset")
    parser.add_argument("--num-samples", type=int, default=200,
                        help="Number of synthetic images to generate")
    parser.add_argument("--output-dir", type=str, default="data/raw/chexpert",
                        help="Output directory for dataset")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    generate_dataset(args.num_samples, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
