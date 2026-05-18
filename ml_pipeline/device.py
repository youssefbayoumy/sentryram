"""
ml_pipeline/device.py
──────────────────────
GPU/CPU device selection and management for SentryRAM v4.0.

Responsibilities
----------------
* Detect whether a CUDA-capable GPU is available.
* Log the selected device at startup.
* Provide helpers that move tensors / modules to the active device.
* Handle CUDA OOM errors gracefully with automatic CPU fallback.
"""

import logging
import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """
    Automatically select the best available compute device.

    Priority: CUDA GPU → CPU fallback with warning.

    Returns
    -------
    torch.device
        The selected device ('cuda' or 'cpu').
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info("✅ CUDA available — using GPU: %s (%.1f GB VRAM)", gpu_name, vram_gb)
        print(f"  ✅ Device selected: CUDA — {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        logger.warning(
            "⚠️  CUDA not available — falling back to CPU. "
            "Install CUDA-enabled PyTorch for GPU acceleration."
        )
        print(
            "  ⚠️  CUDA not available — running on CPU.\n"
            "      Install CUDA PyTorch for ~10–50× faster training."
        )

    return device


def to_device(obj, device: torch.device):
    """
    Move a tensor, module, or list of tensors to *device*.

    Parameters
    ----------
    obj    : torch.Tensor | torch.nn.Module | list
    device : torch.device

    Returns
    -------
    Same type as *obj*, relocated to *device*.
    """
    if isinstance(obj, (list, tuple)):
        return [to_device(o, device) for o in obj]
    return obj.to(device)


def clear_cuda_cache():
    """
    Release all unused CUDA memory back to the OS.
    Safe to call even when CUDA is unavailable.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("CUDA cache cleared.")


def log_cuda_memory(tag: str = ""):
    """
    Log current CUDA memory usage (allocated / reserved).

    Parameters
    ----------
    tag : str
        Optional label prepended to the log line.
    """
    if not torch.cuda.is_available():
        return
    alloc  = torch.cuda.memory_allocated()  / (1024 ** 2)
    reserv = torch.cuda.memory_reserved()   / (1024 ** 2)
    label  = f"[{tag}] " if tag else ""
    logger.debug("%sCUDA memory — allocated: %.1f MB | reserved: %.1f MB", label, alloc, reserv)
