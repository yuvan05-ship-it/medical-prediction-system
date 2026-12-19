"""
Patient-level data splitting to prevent data leakage.
Supports stratified, group-based, and official fold splits.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
    GroupKFold,
    train_test_split,
)
from collections import Counter
import warnings


class PatientLevelSplit:
    """
    Create patient-level train/val/test splits ensuring no patient appears
    in multiple splits. Supports stratification by label or label cardinality.
    """

    def __init__(
        self,
        method: str = "patient",  # patient, group, stratified, stratified_group, official_folds
        ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        stratify_by: str = "label",  # label, label_cardinality, primary_label, none
        seed: int = 42,
        n_splits: int = 5,
    ):
        """
        Args:
            method: Splitting method
            ratios: Train/val/test ratios (must sum to 1.0)
            stratify_by: Stratification strategy
            seed: Random seed
            n_splits: Number of folds for cross-validation
        """
        self.method = method
        self.ratios = ratios
        self.stratify_by = stratify_by
        self.seed = seed
        self.n_splits = n_splits

        assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1.0"
        assert method in ["patient", "group", "stratified", "stratified_group", "official_folds"]

        self.rng = np.random.default_rng(seed)

    def split(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
        label_col: Optional[str] = None,
        fold_col: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Create train/val/test splits.

        Args:
            df: DataFrame with patient IDs and labels
            patient_id_col: Column name for patient IDs
            label_col: Column name for labels (required for stratification)
            fold_col: Column name for official folds (required for official_folds)

        Returns:
            Dictionary with 'train', 'val', 'test' indices
        """
        if self.method == "official_folds":
            return self._official_folds_split(df, fold_col)
        elif self.method == "patient":
            return self._patient_split(df, patient_id_col, label_col)
        elif self.method == "group":
            return self._group_split(df, patient_id_col)
        elif self.method == "stratified":
            return self._stratified_split(df, patient_id_col, label_col)
        elif self.method == "stratified_group":
            return self._stratified_group_split(df, patient_id_col, label_col)

    def _patient_split(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
        label_col: Optional[str],
    ) -> Dict[str, np.ndarray]:
        """Simple patient-level random split."""
        unique_patients = df[patient_id_col].unique()
        self.rng.shuffle(unique_patients)

        n_train = int(len(unique_patients) * self.ratios[0])
        n_val = int(len(unique_patients) * self.ratios[1])

        train_patients = unique_patients[:n_train]
        val_patients = unique_patients[n_train:n_train + n_val]
        test_patients = unique_patients[n_train + n_val:]

        return {
            "train": df[patient_id_col].isin(train_patients).values,
            "val": df[patient_id_col].isin(val_patients).values,
            "test": df[patient_id_col].isin(test_patients).values,
        }

    def _group_split(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
    ) -> Dict[str, np.ndarray]:
        """GroupKFold style split (no stratification)."""
        unique_patients = df[patient_id_col].unique()
        n_patients = len(unique_patients)

        # Use GroupKFold for consistent splits
        gkf = GroupKFold(n_splits=self.n_splits)
        groups = df[patient_id_col].values

        # Get first fold as test
        for train_idx, test_idx in gkf.split(df, groups=groups):
            break

        test_patients = unique_patients[test_idx]
        train_val_patients = unique_patients[train_idx]

        # Split train_val into train/val
        self.rng.shuffle(train_val_patients)
        n_train = int(len(train_val_patients) * (self.ratios[0] / (self.ratios[0] + self.ratios[1])))

        train_patients = train_val_patients[:n_train]
        val_patients = train_val_patients[n_train:]

        return {
            "train": df[patient_id_col].isin(train_patients).values,
            "val": df[patient_id_col].isin(val_patients).values,
            "test": df[patient_id_col].isin(test_patients).values,
        }

    def _stratified_split(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
        label_col: str,
    ) -> Dict[str, np.ndarray]:
        """Stratified split by patient-level label."""
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found")

        # Get patient-level labels (mode for multilabel, value for single)
        patient_labels = df.groupby(patient_id_col)[label_col].agg(
            lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]
        ).reset_index()

        unique_patients = patient_labels[patient_id_col].values
        patient_y = patient_labels[label_col].values

        # Stratified split using sklearn
        train_patients, test_patients = train_test_split(
            unique_patients,
            test_size=self.ratios[2],
            stratify=patient_y,
            random_state=self.seed,
        )

        # Further split train into train/val
        train_val_ratio = self.ratios[0] / (self.ratios[0] + self.ratios[1])
        train_y = patient_labels[patient_labels[patient_id_col].isin(train_patients)][label_col].values
        train_patients, val_patients = train_test_split(
            train_patients,
            test_size=1 - train_val_ratio,
            stratify=train_y,
            random_state=self.seed,
        )

        return {
            "train": df[patient_id_col].isin(train_patients).values,
            "val": df[patient_id_col].isin(val_patients).values,
            "test": df[patient_id_col].isin(test_patients).values,
        }

    def _stratified_group_split(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
        label_col: str,
    ) -> Dict[str, np.ndarray]:
        """StratifiedGroupKFold split - maintains both patient grouping and stratification."""
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found")

        # Patient-level labels
        patient_labels = df.groupby(patient_id_col)[label_col].agg(
            lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]
        ).reset_index()

        unique_patients = patient_labels[patient_id_col].values
        patient_y = patient_labels[label_col].values
        groups = patient_labels[patient_id_col].values

        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        # Get first fold as test
        for train_val_idx, test_idx in sgkf.split(unique_patients, patient_y, groups):
            break

        test_patients = unique_patients[test_idx]
        train_val_patients = unique_patients[train_val_idx]
        train_val_y = patient_y[train_val_idx]

        # Split train_val into train/val
        sgkf2 = StratifiedGroupKFold(
            n_splits=int(1 / self.ratios[1]) if self.ratios[1] > 0 else 2,
            shuffle=True,
            random_state=self.seed,
        )
        for train_idx, val_idx in sgkf2.split(train_val_patients, train_val_y, train_val_patients):
            break

        train_patients = train_val_patients[train_idx]
        val_patients = train_val_patients[val_idx]

        return {
            "train": df[patient_id_col].isin(train_patients).values,
            "val": df[patient_id_col].isin(val_patients).values,
            "test": df[patient_id_col].isin(test_patients).values,
        }

    def _official_folds_split(
        self,
        df: pd.DataFrame,
        fold_col: str,
    ) -> Dict[str, np.ndarray]:
        """Use official predefined folds (e.g., PTB-XL strat_fold)."""
        if fold_col not in df.columns:
            raise ValueError(f"Fold column '{fold_col}' not found")

        # Default PTB-XL style: folds 1-8 train, 9 val, 10 test
        train_folds = list(range(1, 9))
        val_folds = [9]
        test_folds = [10]

        return {
            "train": df[fold_col].isin(train_folds).values,
            "val": df[fold_col].isin(val_folds).values,
            "test": df[fold_col].isin(test_folds).values,
        }

    def get_cv_splits(
        self,
        df: pd.DataFrame,
        patient_id_col: str,
        label_col: Optional[str] = None,
    ) -> List[Dict[str, np.ndarray]]:
        """Generate cross-validation splits."""
        splits = []

        if self.method == "stratified_group" and label_col:
            patient_labels = df.groupby(patient_id_col)[label_col].agg(
                lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]
            ).reset_index()

            unique_patients = patient_labels[patient_id_col].values
            patient_y = patient_labels[label_col].values
            groups = patient_labels[patient_id_col].values

            sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

            for train_val_idx, test_idx in sgkf.split(unique_patients, patient_y, groups):
                test_patients = unique_patients[test_idx]
                train_val_patients = unique_patients[train_val_idx]
                train_val_y = patient_y[train_val_idx]

                # Split train_val
                sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=self.seed)
                for train_idx, val_idx in sgkf2.split(train_val_patients, train_val_y, train_val_patients):
                    break

                train_patients = train_val_patients[train_idx]
                val_patients = train_val_patients[val_idx]

                splits.append({
                    "train": df[patient_id_col].isin(train_patients).values,
                    "val": df[patient_id_col].isin(val_patients).values,
                    "test": df[patient_id_col].isin(test_patients).values,
                })

        return splits


def create_splits(
    df: pd.DataFrame,
    patient_id_col: str,
    label_col: Optional[str] = None,
    fold_col: Optional[str] = None,
    method: str = "patient",
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    stratify_by: str = "label",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Convenience function to create splits.

    Args:
        df: DataFrame with data
        patient_id_col: Patient ID column
        label_col: Label column for stratification
        fold_col: Official fold column
        method: Split method
        ratios: Train/val/test ratios
        stratify_by: Stratification strategy
        seed: Random seed

    Returns:
        Dictionary with train/val/test boolean masks
    """
    splitter = PatientLevelSplit(
        method=method,
        ratios=ratios,
        stratify_by=stratify_by,
        seed=seed,
    )
    return splitter.split(df, patient_id_col, label_col, fold_col)


def analyze_split(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    patient_id_col: str,
    label_col: str,
) -> Dict[str, Any]:
    """
    Analyze split quality: class distribution, patient overlap, etc.

    Returns:
        Dictionary with split statistics
    """
    stats = {}

    for split_name, mask in splits.items():
        split_df = df[mask]
        n_samples = len(split_df)
        n_patients = split_df[patient_id_col].nunique()

        # Class distribution
        if label_col in split_df.columns:
            class_dist = split_df[label_col].value_counts().to_dict()
        else:
            class_dist = {}

        stats[split_name] = {
            "n_samples": int(n_samples),
            "n_patients": int(n_patients),
            "class_distribution": class_dist,
        }

    # Check patient overlap
    patient_sets = {
        name: set(df[mask][patient_id_col].unique())
        for name, mask in splits.items()
    }

    overlap = {}
    for name1, set1 in patient_sets.items():
        for name2, set2 in patient_sets.items():
            if name1 < name2:
                overlap[f"{name1}_vs_{name2}"] = len(set1 & set2)

    stats["patient_overlap"] = overlap
    stats["no_leakage"] = all(v == 0 for v in overlap.values())

    return stats


def print_split_stats(stats: Dict[str, Any]) -> None:
    """Pretty print split statistics."""
    print("\n=== Split Analysis ===")
    for split_name, info in stats.items():
        if split_name in ["patient_overlap", "no_leakage"]:
            continue
        print(f"\n{split_name.upper()}:")
        print(f"  Samples: {info['n_samples']}")
        print(f"  Patients: {info['n_patients']}")
        print(f"  Class Distribution: {info['class_distribution']}")

    print(f"\nPatient Overlap: {stats['patient_overlap']}")
    print(f"No Data Leakage: {stats['no_leakage']}")