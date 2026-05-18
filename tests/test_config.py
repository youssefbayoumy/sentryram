"""
tests/test_config.py
Tests that all config paths and values are sane.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml_pipeline import config


class TestConfigPaths:
    def test_base_dir_exists(self):
        assert os.path.isdir(config.BASE_DIR), f"BASE_DIR not found: {config.BASE_DIR}"

    def test_archive_dir_exists(self):
        assert os.path.isdir(config.ARCHIVE_DIR), (
            f"archive/ directory missing — CICIDS2017 dataset not in place"
        )

    def test_archive_contains_csvs(self):
        import glob
        csvs = glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv"))
        assert len(csvs) > 0, "No CSV files found in archive/"

    def test_model_dir_created_or_creatable(self):
        """Model dir is created on first train — just check parent dir is writable."""
        parent = os.path.dirname(config.MODEL_DIR)
        assert os.access(parent, os.W_OK), f"Cannot write to {parent}"


class TestConfigValues:
    def test_split_ratios_sum_to_one(self):
        total = config.TRAIN_RATIO + config.VAL_RATIO + config.TEST_RATIO
        assert abs(total - 1.0) < 1e-6, f"Split ratios sum to {total}, expected 1.0"

    def test_hyperparams_are_positive(self):
        assert config.NUM_EPOCHS > 0
        assert config.BATCH_SIZE > 0
        assert config.LEARNING_RATE > 0
        assert config.DROPOUT_RATE >= 0
        assert config.EARLY_STOP_PATIENCE > 0

    def test_label_column_defined(self):
        assert isinstance(config.LABEL_COLUMN, str)
        assert len(config.LABEL_COLUMN.strip()) > 0

    def test_hidden_layers_nonempty(self):
        assert isinstance(config.HIDDEN_LAYERS, list)
        assert len(config.HIDDEN_LAYERS) >= 1
        assert all(h > 0 for h in config.HIDDEN_LAYERS)

    def test_confidence_threshold_in_range(self):
        assert 0.0 < config.CONFIDENCE_THRESHOLD < 1.0
