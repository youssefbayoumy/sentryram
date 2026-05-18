"""
tests/test_data_loader.py
Tests for the data loading and preprocessing pipeline.
Uses small synthetic DataFrames to avoid requiring the full archive/ dataset.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
import torch
from unittest.mock import patch

from ml_pipeline import config


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_synthetic_df(n_rows: int = 200, n_features: int = 78,
                       n_classes: int = 3, seed: int = 42) -> pd.DataFrame:
    """Create a minimal CICIDS2017-shaped DataFrame for testing."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_rows, n_features))
    # Introduce some Inf/NaN to verify cleaning
    data[0, 0]  = np.inf
    data[1, 1]  = -np.inf
    data[2, 2]  = np.nan

    labels = [f"Class_{i % n_classes}" for i in range(n_rows)]
    cols   = [f"feature_{i}" for i in range(n_features)] + [config.LABEL_COLUMN.strip()]
    return pd.DataFrame(
        np.column_stack([data, labels]),
        columns=cols,
    ).astype({c: float for c in cols[:-1]})


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestSyntheticPreprocessing:
    """Tests that don't require the actual archive/ dataset."""

    def test_label_column_config_strips(self):
        """Config LABEL_COLUMN stripped must equal 'Label'."""
        assert config.LABEL_COLUMN.strip() == "Label"

    def test_synthetic_df_shape(self):
        df = _make_synthetic_df(200, 78)
        assert df.shape == (200, 79)  # 78 features + 1 label

    def test_inf_detection_in_synthetic(self):
        df = _make_synthetic_df(100, 78)
        feat_cols = [c for c in df.columns if c != config.LABEL_COLUMN.strip()]
        has_inf = np.isinf(df[feat_cols].values.astype(float)).any()
        assert has_inf, "Synthetic fixture should contain Inf values for cleaning test"

    def test_nan_detection_in_synthetic(self):
        df = _make_synthetic_df(100, 78)
        feat_cols = [c for c in df.columns if c != config.LABEL_COLUMN.strip()]
        has_nan = np.isnan(df[feat_cols].values.astype(float)).any()
        assert has_nan, "Synthetic fixture should contain NaN values for cleaning test"

    def test_inf_nan_cleaned_by_replace(self):
        """Verify our cleaning strategy actually works."""
        df = _make_synthetic_df(100, 78)
        feat_cols = [c for c in df.columns if c != config.LABEL_COLUMN.strip()]
        X = df[feat_cols].values.astype(float)
        # Replicate cleaning from data_loader
        X = np.where(np.isinf(X), np.nan, X)
        col_medians = np.nanmedian(X, axis=0)
        for j in range(X.shape[1]):
            mask = np.isnan(X[:, j])
            X[mask, j] = col_medians[j]
        assert not np.isinf(X).any(), "Inf still present after cleaning"
        assert not np.isnan(X).any(), "NaN still present after cleaning"

    def test_label_encoding_unique(self):
        """Each unique class string should get a unique integer."""
        df = _make_synthetic_df(300, 10, n_classes=5)
        label_col = config.LABEL_COLUMN.strip()
        raw_labels = df[label_col].unique()
        encoded    = {lbl: i for i, lbl in enumerate(sorted(raw_labels))}
        assert len(encoded) == len(raw_labels)
        assert len(set(encoded.values())) == len(raw_labels)

    def test_train_val_test_split_sizes(self):
        """Verify split ratios produce correct partition sizes."""
        n = 1000
        train_n = int(n * config.TRAIN_RATIO)
        val_n   = int(n * config.VAL_RATIO)
        test_n  = n - train_n - val_n
        assert train_n + val_n + test_n == n
        assert train_n > val_n > 0
        assert test_n > 0


class TestDataLoaderIntegration:
    """Integration tests that require archive/ to exist. Skip if not available."""

    @pytest.fixture(autouse=True)
    def skip_if_no_archive(self):
        import glob
        csvs = glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv"))
        if not csvs:
            pytest.skip("archive/ directory is empty — skipping integration tests")

    def test_load_single_csv_has_label_column(self):
        """After loading and stripping, 'Label' must be present."""
        import glob
        from ml_pipeline.data_loader import _load_single_csv
        csv = sorted(glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv")))[0]
        df  = _load_single_csv(csv, sample_n=500)
        assert config.LABEL_COLUMN.strip() in df.columns, \
            f"Label column missing after load. Columns: {df.columns.tolist()[:10]}"

    def test_load_single_csv_no_inf(self):
        import glob
        from ml_pipeline.data_loader import _load_single_csv
        csv = sorted(glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv")))[0]
        df  = _load_single_csv(csv, sample_n=500)
        feat_cols = [c for c in df.columns if c != config.LABEL_COLUMN.strip()]
        assert not np.isinf(df[feat_cols].values.astype(float)).any(), \
            "Inf values remain after loading"

    def test_load_single_csv_no_nan(self):
        import glob
        from ml_pipeline.data_loader import _load_single_csv
        csv = sorted(glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv")))[0]
        df  = _load_single_csv(csv, sample_n=500)
        feat_cols = [c for c in df.columns if c != config.LABEL_COLUMN.strip()]
        assert not np.isnan(df[feat_cols].values.astype(float)).any(), \
            "NaN values remain after loading"

    def test_load_single_csv_sample_limit(self):
        import glob
        from ml_pipeline.data_loader import _load_single_csv
        csv     = sorted(glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv")))[0]
        df      = _load_single_csv(csv, sample_n=200)
        assert len(df) <= 200, f"Expected ≤200 rows, got {len(df)}"
