"""
ml_pipeline/data_loader.py
───────────────────────────
GPU-optimised data loading and preprocessing for SentryRAM v4.0.

Handles the CICIDS2017 dataset stored in archive/*.csv.

Pipeline
--------
1. Discover and load all CSV files from the archive directory.
2. Clean: drop infinite values, fill NaN, strip column name whitespace.
3. Encode: map string labels → integer class IDs.
4. Scale: StandardScaler fitted only on training data to prevent leakage.
5. Split: stratified train / val / test split.
6. Wrap:  PyTorch Dataset + DataLoader with pin_memory for GPU transfer.
"""

import os
import glob
import json
import logging
import pickle
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

from . import config

logger = logging.getLogger(__name__)


# ── Dataset Wrapper ────────────────────────────────────────────────────────────

class NetworkFlowDataset(Dataset):
    """
    Minimal PyTorch Dataset wrapping pre-processed numpy arrays.

    Parameters
    ----------
    X : np.ndarray  shape (N, F)  float32 feature matrix
    y : np.ndarray  shape (N,)    int64 class indices
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # Store as float32 / int64 tensors for CUDA compatibility
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ── Internal helpers ───────────────────────────────────────────────────────────

def _discover_csv_files() -> List[str]:
    """Return sorted list of CSV paths found in ARCHIVE_DIR."""
    pattern = os.path.join(config.ARCHIVE_DIR, "*.csv")
    files   = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{config.ARCHIVE_DIR}'.\n"
            "Please ensure the archive/ folder contains CICIDS2017 CSV files."
        )
    logger.info("Found %d CSV file(s) in %s", len(files), config.ARCHIVE_DIR)
    return files


def _load_single_csv(path: str, sample_n: int | None) -> pd.DataFrame:
    """
    Load one CSV, optionally sampling *sample_n* rows.

    Parameters
    ----------
    path     : CSV file path
    sample_n : Maximum rows to keep (None = all rows)

    Returns
    -------
    pd.DataFrame
    """
    filename = os.path.basename(path)
    try:
        # engine="c" is fastest; dtype_backend="numpy_nullable" skips ArrowStrings
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to read '{filename}': {exc}") from exc

    # Strip leading/trailing whitespace from column names
    df.columns = df.columns.str.strip()

    if config.LABEL_COLUMN.strip() not in df.columns:
        raise ValueError(
            f"Label column '{config.LABEL_COLUMN.strip()}' not found in '{filename}'.\n"
            f"Available columns: {list(df.columns)}"
        )

    if sample_n is not None and len(df) > sample_n:
        # Simple random sample — stratified balance is handled globally in
        # load_and_preprocess() via train_test_split(stratify=y).
        # NOTE: pandas 3.0 removed groupby().apply(include_groups=True),
        # which caused the grouped-by column to vanish from the result.
        df = df.sample(n=sample_n, random_state=config.SEED).reset_index(drop=True)

    logger.info("  Loaded %-60s  rows=%d", filename, len(df))
    return df


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove infinities and fill NaN with column medians.

    CICIDS2017 contains Inf values in 'Flow Bytes/s' and 'Flow Packets/s'.
    """
    # Replace ±Inf with NaN first
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill NaN with the column median (robust to outliers)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df


def _build_label_map(labels: pd.Series) -> Dict[str, int]:
    """
    Create a deterministic string→int mapping sorted alphabetically.
    BENIGN is always class 0 for easy binary interpretation.
    """
    unique = sorted(labels.unique())
    # Ensure BENIGN is index 0
    if "BENIGN" in unique:
        unique.remove("BENIGN")
        unique = ["BENIGN"] + unique
    return {name: idx for idx, name in enumerate(unique)}


# ── Public API ─────────────────────────────────────────────────────────────────

def load_and_preprocess(
    sample_per_file: int | None = config.SAMPLE_PER_FILE,
) -> Tuple[
    DataLoader, DataLoader, DataLoader,
    StandardScaler, Dict[str, int], int
]:
    """
    Full data pipeline: load → clean → encode → scale → split → DataLoader.

    Parameters
    ----------
    sample_per_file : int or None
        Rows to sample from each CSV. None = all rows.

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    scaler                                : fitted StandardScaler (saved to disk)
    label_map                             : {class_name: int_index}
    num_features                          : int
    """
    logger.info("═══ Starting data preprocessing pipeline ═══")
    print("\n📂 Loading CICIDS2017 dataset from archive/ …")

    # 1. Discover CSVs
    csv_files = _discover_csv_files()

    # 2. Load & concatenate all files
    frames: List[pd.DataFrame] = []
    for path in csv_files:
        df_file = _load_single_csv(path, sample_per_file)
        frames.append(df_file)

    df = pd.concat(frames, ignore_index=True)
    logger.info("Combined dataset: %d rows", len(df))
    print(f"  ✅ Combined dataset: {len(df):,} rows from {len(csv_files)} files")

    # 3. Clean
    df = _clean_dataframe(df)
    label_col = config.LABEL_COLUMN.strip()

    # 4. Build label map and encode target
    label_map = _build_label_map(df[label_col])
    y = df[label_col].map(label_map).values.astype(np.int64)

    # 5. Separate features (drop the label column)
    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols].values.astype(np.float32)
    num_features = X.shape[1]

    # Print class distribution
    print(f"  📊 Classes ({len(label_map)}):")
    for name, idx in sorted(label_map.items(), key=lambda x: x[1]):
        count = int((y == idx).sum())
        print(f"      [{idx:2d}] {name:<40s}  {count:>8,}")

    # 6. Stratified train / val / test split
    # First split: separate test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=config.TEST_RATIO,
        random_state=config.SEED,
        stratify=y,
    )
    # Second split: separate val from trainval
    val_relative = config.VAL_RATIO / (config.TRAIN_RATIO + config.VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_relative,
        random_state=config.SEED,
        stratify=y_trainval,
    )
    logger.info(
        "Split sizes — train: %d | val: %d | test: %d",
        len(X_train), len(X_val), len(X_test)
    )
    print(
        f"\n  📈 Split — Train: {len(X_train):,} | "
        f"Val: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # 7. Scale features (fit ONLY on training data to prevent leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    # 8. Persist scaler and label map
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    with open(config.SCALER_FILE, "wb") as f:
        pickle.dump(scaler, f)
    with open(config.LABEL_MAP_FILE, "w") as f:
        json.dump(label_map, f, indent=2)
    logger.info("Scaler saved → %s", config.SCALER_FILE)
    logger.info("Label map saved → %s", config.LABEL_MAP_FILE)

    # 9. Build DataLoaders
    # pin_memory=True pre-pins CPU tensors for faster GPU transfers
    pin = config.PIN_MEMORY and torch.cuda.is_available()
    nw  = config.NUM_WORKERS

    train_loader = DataLoader(
        NetworkFlowDataset(X_train, y_train),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        NetworkFlowDataset(X_val, y_val),
        batch_size=config.BATCH_SIZE * 2,  # larger batch for eval (no grad)
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        NetworkFlowDataset(X_test, y_test),
        batch_size=config.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    print(f"  ✅ DataLoaders ready (batch_size={config.BATCH_SIZE}, pin_memory={pin})\n")
    return train_loader, val_loader, test_loader, scaler, label_map, num_features
