"""
tests/test_inference.py
Tests for the production inference engine (NetworkIntrusionPredictor).
Requires a trained checkpoint — skipped if ml_models/ is absent.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch

from ml_pipeline import config
from ml_pipeline.device import get_device


# ── Fixture: skip if no checkpoint ────────────────────────────────────────────

@pytest.fixture(scope="module")
def predictor():
    if not os.path.isfile(config.CHECKPOINT_FILE):
        pytest.skip("No trained checkpoint found — run python3 train.py first")
    if not os.path.isfile(config.SCALER_FILE):
        pytest.skip("No scaler found — run python3 train.py first")
    from ml_pipeline.inference import NetworkIntrusionPredictor
    return NetworkIntrusionPredictor(device=get_device())


@pytest.fixture(scope="module")
def label_map():
    import json
    if not os.path.isfile(config.LABEL_MAP_FILE):
        pytest.skip("No label_map.json found")
    with open(config.LABEL_MAP_FILE) as f:
        return json.load(f)


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestPredictorLoading:
    def test_predictor_loads(self, predictor):
        assert predictor is not None

    def test_label_map_nonempty(self, label_map):
        assert len(label_map) > 0

    def test_benign_in_label_map(self, label_map):
        assert "BENIGN" in label_map, \
            f"BENIGN class missing from label_map. Keys: {list(label_map.keys())[:5]}"


class TestBatchInference:
    def test_predict_batch_numpy_returns_correct_length(self, predictor):
        X = np.random.randn(10, 78).astype(np.float32)
        labels, confs = predictor.predict_batch_numpy(X)
        assert len(labels) == 10
        assert len(confs) == 10

    def test_confidences_in_range(self, predictor):
        X = np.random.randn(20, 78).astype(np.float32)
        _, confs = predictor.predict_batch_numpy(X)
        assert all(0.0 <= c <= 1.0 for c in confs), \
            f"Confidence out of [0,1]: {[c for c in confs if not 0<=c<=1]}"

    def test_labels_are_strings(self, predictor):
        X = np.random.randn(5, 78).astype(np.float32)
        labels, _ = predictor.predict_batch_numpy(X)
        assert all(isinstance(l, str) for l in labels), \
            "All labels should be strings (class names)"

    def test_labels_are_known_classes(self, predictor, label_map):
        X = np.random.randn(50, 78).astype(np.float32)
        labels, _ = predictor.predict_batch_numpy(X)
        known = set(label_map.keys())
        unknown = [l for l in labels if l not in known]
        assert len(unknown) == 0, f"Unknown label(s) returned: {set(unknown)}"

    def test_single_row_batch(self, predictor):
        X = np.random.randn(1, 78).astype(np.float32)
        labels, confs = predictor.predict_batch_numpy(X)
        assert len(labels) == 1
        assert 0.0 <= confs[0] <= 1.0

    def test_large_batch(self, predictor):
        X = np.random.randn(1024, 78).astype(np.float32)
        labels, confs = predictor.predict_batch_numpy(X)
        assert len(labels) == 1024

    def test_all_zero_input(self, predictor):
        """Model should not crash or produce NaN on all-zero input."""
        X = np.zeros((4, 78), dtype=np.float32)
        labels, confs = predictor.predict_batch_numpy(X)
        assert len(labels) == 4
        assert not any(np.isnan(c) for c in confs), "NaN confidence on zero input"


class TestPredictDict:
    def test_predict_returns_required_keys(self, predictor):
        features = {f"feature_{i}": 0.0 for i in range(78)}
        result   = predictor.predict(features)
        for key in ("label", "confidence", "is_attack", "uncertain"):
            assert key in result, f"Missing key '{key}' in predict() result"

    def test_predict_confidence_in_range(self, predictor):
        features = {f"feature_{i}": float(i) for i in range(78)}
        result   = predictor.predict(features)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_predict_is_attack_bool(self, predictor):
        features = {f"feature_{i}": 0.0 for i in range(78)}
        result   = predictor.predict(features)
        assert isinstance(result["is_attack"], bool)

    def test_predict_uncertain_matches_threshold(self, predictor):
        features = {f"feature_{i}": 0.0 for i in range(78)}
        result   = predictor.predict(features)
        expected_uncertain = result["confidence"] < config.CONFIDENCE_THRESHOLD
        assert result["uncertain"] == expected_uncertain
