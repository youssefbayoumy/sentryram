"""
tests/test_model.py
Tests for the IntrusionDetectionNet architecture.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import pytest
from ml_pipeline import config
from ml_pipeline.model import IntrusionDetectionNet


N_FEATURES = 78   # CICIDS2017 has 79 cols minus 1 label
N_CLASSES  = 15


@pytest.fixture(scope="module")
def model():
    return IntrusionDetectionNet(
        num_features=N_FEATURES,
        num_classes=N_CLASSES,
        hidden_layers=config.HIDDEN_LAYERS,
        dropout=config.DROPOUT_RATE,
    )


class TestModelArchitecture:
    def test_instantiation(self, model):
        assert model is not None

    def test_parameter_count_positive(self, model):
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params > 0, "Model has no trainable parameters"

    def test_forward_pass_shape(self, model):
        """Output logits must be (batch, num_classes)."""
        model.eval()
        x = torch.randn(32, N_FEATURES)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (32, N_CLASSES), f"Expected (32, {N_CLASSES}), got {out.shape}"

    def test_forward_pass_single_sample(self, model):
        model.eval()
        x = torch.randn(1, N_FEATURES)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, N_CLASSES)

    def test_no_nan_in_output(self, model):
        model.eval()
        x = torch.randn(64, N_FEATURES)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any(), "NaN values detected in model output"

    def test_no_inf_in_output(self, model):
        model.eval()
        x = torch.randn(64, N_FEATURES)
        with torch.no_grad():
            out = model(x)
        assert not torch.isinf(out).any(), "Inf values detected in model output"

    def test_output_changes_with_input(self, model):
        """Different inputs should produce different outputs (model is not constant)."""
        model.eval()
        x1 = torch.randn(4, N_FEATURES)
        x2 = torch.randn(4, N_FEATURES)
        with torch.no_grad():
            o1 = model(x1)
            o2 = model(x2)
        assert not torch.allclose(o1, o2), "Model returns identical output for different inputs"

    def test_softmax_probabilities_sum_to_one(self, model):
        model.eval()
        x = torch.randn(16, N_FEATURES)
        with torch.no_grad():
            logits = model(x)
            probs  = torch.softmax(logits, dim=1)
        sums = probs.sum(dim=1)
        assert torch.allclose(sums, torch.ones(16), atol=1e-5), \
            "Softmax probabilities do not sum to 1"

    def test_different_num_classes(self):
        """Model should work with any positive num_classes."""
        for nc in [2, 5, 100]:
            m = IntrusionDetectionNet(num_features=N_FEATURES, num_classes=nc)
            m.eval()
            x = torch.randn(8, N_FEATURES)
            with torch.no_grad():
                out = m(x)
            assert out.shape == (8, nc)

    def test_train_mode_vs_eval_mode(self, model):
        """Dropout should make outputs differ in train mode for the same input."""
        torch.manual_seed(0)
        x = torch.randn(32, N_FEATURES)
        model.train()
        with torch.no_grad():
            o1 = model(x)
            o2 = model(x)
        # At least some outputs should differ due to dropout
        model.eval()
        assert not torch.allclose(o1, o2), \
            "Train-mode outputs are identical (dropout may not be active)"
