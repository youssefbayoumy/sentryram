"""
ml_pipeline/model_io.py
────────────────────────
Model saving and loading utilities for SentryRAM v4.0.

Functions
---------
save_metadata()  – persist training metadata (hyper-params, timing, history)
load_checkpoint() – reload best checkpoint onto any device
"""

import json
import logging
import time
from typing import Dict

import torch

from . import config
from .model import IntrusionDetectionNet

logger = logging.getLogger(__name__)


def save_metadata(
    label_map:       Dict[str, int],
    history:         Dict,
    num_features:    int,
    training_time_s: float,
):
    """
    Persist training metadata to JSON so the inference module can
    reconstruct the model without command-line arguments.

    Parameters
    ----------
    label_map        : {class_name: int_index}
    history          : epoch-level metrics from trainer.train()
    num_features     : number of input features
    training_time_s  : total wall-clock training time in seconds
    """
    import os
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    metadata = {
        "version":         "4.0.0",
        "timestamp":       time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_features":    num_features,
        "num_classes":     len(label_map),
        "label_map":       label_map,
        "hidden_layers":   config.HIDDEN_LAYERS,
        "dropout":         config.DROPOUT_RATE,
        "batch_size":      config.BATCH_SIZE,
        "epochs_trained":  len(history["train_loss"]),
        "training_time_s": round(training_time_s, 1),
        "best_val_loss":   float(min(history["val_loss"])),
        "best_val_acc":    float(max(history["val_acc"])),
        "history":         history,
    }

    # Merge with any existing metadata (e.g. test_metrics written by evaluator)
    try:
        with open(config.METADATA_FILE, "r") as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}

    existing.update(metadata)

    with open(config.METADATA_FILE, "w") as f:
        json.dump(existing, f, indent=2)

    logger.info("Metadata saved → %s", config.METADATA_FILE)
    print(f"  💾 Training metadata saved → {config.METADATA_FILE}")


def load_checkpoint(device: torch.device) -> "IntrusionDetectionNet":
    """
    Load the best-checkpoint model onto *device*.

    Reads model architecture parameters from the checkpoint itself so
    there is no need to pass them as arguments.

    Parameters
    ----------
    device : torch.device  Target device ('cuda' or 'cpu')

    Returns
    -------
    IntrusionDetectionNet  in eval mode on *device*

    Raises
    ------
    FileNotFoundError  if the checkpoint file does not exist.
    RuntimeError       if the checkpoint is corrupted.
    """
    if not config.CHECKPOINT_FILE or not __import__("os").path.exists(config.CHECKPOINT_FILE):
        raise FileNotFoundError(
            f"Checkpoint not found at '{config.CHECKPOINT_FILE}'.\n"
            "Run `python train.py` first to train the model."
        )

    logger.info("Loading checkpoint from %s", config.CHECKPOINT_FILE)
    print(f"\n  📦 Loading checkpoint: {config.CHECKPOINT_FILE}")

    try:
        ckpt = torch.load(config.CHECKPOINT_FILE, map_location=device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{config.CHECKPOINT_FILE}': {exc}"
        ) from exc

    cfg  = ckpt["config"]
    model = IntrusionDetectionNet(
        num_features=cfg["num_features"],
        num_classes=cfg["num_classes"],
        hidden_layers=cfg.get("hidden_layers", config.HIDDEN_LAYERS),
        dropout=cfg.get("dropout", config.DROPOUT_RATE),
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    logger.info(
        "Checkpoint loaded — epoch=%d  val_loss=%.4f  val_acc=%.4f",
        ckpt.get("epoch", "?"), ckpt.get("val_loss", 0), ckpt.get("val_acc", 0)
    )
    print(
        f"  ✅ Checkpoint restored  (saved at epoch {ckpt.get('epoch','?')}, "
        f"val_loss={ckpt.get('val_loss',0):.4f}, "
        f"val_acc={ckpt.get('val_acc',0)*100:.2f}%)"
    )
    return model
