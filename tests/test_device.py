"""
tests/test_device.py
Tests for CUDA/CPU device detection and memory helpers.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from ml_pipeline.device import get_device, clear_cuda_cache


class TestDeviceDetection:
    def test_get_device_returns_device(self):
        device = get_device()
        assert isinstance(device, torch.device)

    def test_device_is_valid_type(self):
        device = get_device()
        assert device.type in ("cuda", "cpu"), f"Unexpected device type: {device.type}"

    def test_cpu_device_always_available(self):
        """CPU must always be accessible as a fallback."""
        cpu = torch.device("cpu")
        t = torch.tensor([1.0], device=cpu)
        assert t.item() == 1.0

    def test_clear_cuda_cache_does_not_crash(self):
        """Should be a no-op on CPU, should not raise any exception."""
        clear_cuda_cache()  # must not raise

    def test_tensor_moves_to_selected_device(self):
        device = get_device()
        t = torch.tensor([1.0, 2.0, 3.0]).to(device)
        assert t.device.type == device.type
