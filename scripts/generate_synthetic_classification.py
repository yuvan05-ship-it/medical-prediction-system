#!/usr/bin/env python
"""
Synthetic Classification Data Generator.

Generates synthetic grayscale X-ray-like images with CheXpert-style labels
for testing the training pipeline end-to-end.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


CHEST_XRAY_PATHOLOGIES = [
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


def generate_xray_image(seed: int, size: int = 224) -> np.ndarray:
    """Generate a synthetic grayscale X-ray-like image."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.uint8)

    # Background (dark)
    img[:] = rng.integers(5, 30, size=(size, size), dtype=np.uint8)

    # Rib cage (curved lines)
    for i in range(5):
        center_y = size // 2 + rng.integers(-20, 20)
        center_x = size // 2 + rng.integers(-30, 30)
        radius = rng.integers(40, 80)
        cv2.ellipse(
            img,
            (center_x, center_y),
            (radius, radius // 2),
            0,
            0,
            180,
            int(rng.integers(80, 160)),
            2,
        )

    # Spine (vertical line)
    cv2.line(
        img,
        (size // 2 + rng.integers(-5, 5), size // 4),
        (size // 2 + rng.integers(-5, 5), 3 * size // 4),
        int(rng.integers(100, 180)),
        2,
    )

    # Heart shadow (blob in lower center)
    if rng.random() > 0.3:
        cv2.ellipse(
            img,
            (size // 2 + rng.integers(-10, 10), size * 2 // 3 + rng.integers(-10, 10)),
            (rng.integers(30, 50), rng.integers(20, 40)),
            0,
            0,
            360,
            int(rng.integers(60, 140)),
            -1,
        )

    # Lung fields (lighter areas on sides)
    cv2.ellipse(
        img,
        (size // 3, size // 2),
        (size // 4, size // 3),
        0,
        0,
        360,
        int(rng.integers(40, 100)),
        1,
    )
    cv2.ellipse(
        img,
        (2 * size // 3, size // 2),
        (size // 4, size // 3),
        0,
        0,
        360,
        int(rng.integers(40, 100)),
        1,
    )

    # Add noise
    noise = rng.normal(0, 15, size=(size, size)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add some "pathology" blobs (random bright spots)
    n_blobs = rng.integers(0, 4)
    for _ in range(n_blobs):
        cx = rng.integers(30, size - 30)
        cy = rng.integers(30, size - 30)
        r = rng.integers(5, 20)
        intensity = int(rng.integers(150, 240))
        cv2.circle(img, (cx, cy), r, intensity, -1)

    # Blur slightly
    img = cv2.GaussianBlur(img, (3, 3), 0)

    return img


def generate_labels(seed: int, n_classes: int = 14) -> dict:
    """Generate synthetic multi-label labels with some -1 (uncertain) values."""
    rng = np.random.default_rng(seed)
    labels = {}
    for i, name in enumerate(CHEST_XRAY_PATHOLOGIES):
        # Mostly negative, some positive, occasional uncertain (-1)
        r = rng.random()
        if r < 0.7:
            labels[name] = 0
        elif r < 0.9:
            labels[name] = 1
        else:
            labels[name] = -1  # uncertain
    return labels


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic chest X-ray classification data")
    parser.add_argument("--output-dir", type=str, default="data/raw/chexpert",
                        help="Output directory for images and CSV")
    parser.add_argument("--num-samples", type=int, default=100,
                        help="Number of synthetic images to generate")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Image size (square)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    print(f"Generating {args.num_samples} synthetic X-ray images...")
    print(f"Output: {images_dir}")

    records = []
    patient_ids = [f"P{i:04d}" for i in range(20)]  # 20 patients
    study_ids = [f"S{i:04d}" for i in range(40)]     # 40 studies

    for i in range(args.num_samples):
        seed = args.seed + i
        img = generate_xray_image(seed, args.image_size)

        # Save image
        img_filename = f"image_{i:05d}.png"
        img_path = images_dir / img_filename
        cv2.imwrite(str(img_path), img)

        # Generate labels
        labels = generate_labels(seed)

        # Assign patient/study
        patient_id = rng.choice(patient_ids)
        study_id = rng.choice(study_ids)

        # Store path relative to root_dir (data/raw/chexpert)
        record = {
            "Path": f"images/{img_filename}",
            "PatientID": patient_id,
            "StudyID": study_id,
        }
        record.update(labels)
        records.append(record)

    # Save CSV
    df = pd.DataFrame(records)
    csv_path = output_dir / "train.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nGenerated {len(records)} images")
    print(f"CSV saved to: {csv_path}")
    print(f"Patients: {df['PatientID'].nunique()}")
    print(f"Studies: {df['StudyID'].nunique()}")
    print("\nLabel distribution:")
    for col in CHEST_XRAY_PATHOLOGIES:
        pos = (df[col] == 1).sum()
        neg = (df[col] == 0).sum()
        unc = (df[col] == -1).sum()
        print(f"  {col}: pos={pos}, neg={neg}, uncertain={unc}")


if __name__ == "__main__":
    main()
