"""
ml_pipeline/trainer.py
───────────────────────
Mixed-precision GPU training loop for SentryRAM v4.0.

Features
--------
* Automatic Mixed Precision (AMP) via torch.cuda.amp.GradScaler
* Early stopping to prevent over-fitting
* StepLR learning-rate scheduler
* Class-weighted CrossEntropyLoss for imbalanced CICIDS2017 classes
* Per-epoch ETA estimation
* Best-checkpoint saving (lowest validation loss)
* Proper CUDA memory cleanup after training
"""

import time
import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

from . import config
from .device import clear_cuda_cache, log_cuda_memory

logger = logging.getLogger(__name__)


# ── Utility ────────────────────────────────────────────────────────────────────

def _eta_str(elapsed_s: float, done: int, total: int) -> str:
    """Human-readable ETA string based on elapsed time and progress."""
    if done == 0:
        return "?"
    remaining = elapsed_s / done * (total - done)
    m, s = divmod(int(remaining), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _compute_class_weights(train_loader: DataLoader, num_classes: int, device: torch.device) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from the training loader.
    Gives higher loss weight to rare attack classes.
    """
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for _, labels in train_loader:
        for c in range(num_classes):
            counts[c] += (labels == c).sum()

    # Weight = total_samples / (num_classes * count_per_class)
    total   = counts.sum()
    weights = total / (num_classes * counts.clamp(min=1))
    logger.info("Class weights: %s", weights.numpy().round(3).tolist())
    return weights.to(device)


# ── Epoch-level functions ──────────────────────────────────────────────────────

def _run_epoch(
    model:      nn.Module,
    loader:     DataLoader,
    criterion:  nn.Module,
    device:     torch.device,
    optimizer:  torch.optim.Optimizer | None = None,
    scaler:     torch.cuda.amp.GradScaler | None = None,
    use_amp:    bool = False,
) -> Tuple[float, float]:
    """
    Execute one epoch of forward (+ optional backward) passes.

    Parameters
    ----------
    model     : network (already on *device*)
    loader    : DataLoader for this split
    criterion : loss function
    device    : target device
    optimizer : if provided, runs backward pass (training mode)
    scaler    : AMP GradScaler for mixed-precision
    use_amp   : whether to use torch.autocast

    Returns
    -------
    avg_loss : float
    accuracy : float  (fraction of correct predictions)
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss    = 0.0
    correct       = 0
    total_samples = 0

    ctx = torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda")

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with ctx:
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)

        if is_train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        total_loss    += loss.item() * len(y_batch)
        preds          = logits.argmax(dim=1)
        correct       += (preds == y_batch).sum().item()
        total_samples += len(y_batch)

    avg_loss = total_loss / total_samples
    accuracy = correct   / total_samples
    return avg_loss, accuracy


# ── Public API ─────────────────────────────────────────────────────────────────

def train(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    device:       torch.device,
    label_map:    Dict[str, int],
) -> Dict:
    """
    Full training loop with AMP, early stopping, and checkpoint saving.

    Parameters
    ----------
    model        : IntrusionDetectionNet (already on *device*)
    train_loader : training DataLoader
    val_loader   : validation DataLoader
    device       : compute device
    label_map    : {class_name: int_index} for logging

    Returns
    -------
    history : dict  Keys: train_loss, val_loss, train_acc, val_acc (lists)
    """
    num_classes = len(label_map)
    use_amp     = config.USE_AMP and device.type == "cuda"

    # ── Loss: weighted CrossEntropy for class imbalance ────────────────────────
    print("  ⚖️  Computing class weights for imbalanced dataset …")
    class_weights = _compute_class_weights(train_loader, num_classes, device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimiser + LR scheduler ───────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = StepLR(optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA)

    # ── AMP GradScaler (CUDA-only, harmless on CPU) ────────────────────────────
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"\n  🚀 Training started (AMP={'on' if use_amp else 'off'} | "
        f"device={device} | epochs={config.NUM_EPOCHS})\n"
    )
    logger.info(
        "Training start — AMP=%s | device=%s | epochs=%d | lr=%.0e",
        use_amp, device, config.NUM_EPOCHS, config.LEARNING_RATE
    )

    # ── History + early-stopping state ────────────────────────────────────────
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }
    best_val_loss  = float("inf")
    no_improve_cnt = 0
    train_start    = time.time()

    import os
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # ── Epoch loop ─────────────────────────────────────────────────────────────
    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()
        log_cuda_memory(f"epoch {epoch} start")

        # Training
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, scaler=amp_scaler, use_amp=use_amp
        )

        # Validation (no gradient computation)
        with torch.no_grad():
            val_loss, val_acc = _run_epoch(
                model, val_loader, criterion, device,
                use_amp=use_amp
            )

        scheduler.step()
        epoch_elapsed = time.time() - epoch_start
        total_elapsed = time.time() - train_start
        eta           = _eta_str(total_elapsed, epoch, config.NUM_EPOCHS)

        # Record
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Print row
        improved = "✅" if val_loss < best_val_loss else "  "
        print(
            f"  Epoch {epoch:>3}/{config.NUM_EPOCHS}  "
            f"│ train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"│ train_acc={train_acc*100:.2f}%  val_acc={val_acc*100:.2f}%  "
            f"│ {epoch_elapsed:.1f}s  ETA={eta}  {improved}"
        )
        logger.info(
            "Epoch %d/%d — train_loss=%.4f val_loss=%.4f "
            "train_acc=%.4f val_acc=%.4f elapsed=%.1fs",
            epoch, config.NUM_EPOCHS,
            train_loss, val_loss, train_acc, val_acc, epoch_elapsed
        )

        # ── Save best checkpoint ───────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_cnt = 0
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "val_loss":    val_loss,
                    "val_acc":     val_acc,
                    "config": {
                        "num_features":  model.num_features,
                        "num_classes":   model.num_classes,
                        "hidden_layers": config.HIDDEN_LAYERS,
                        "dropout":       config.DROPOUT_RATE,
                    },
                },
                config.CHECKPOINT_FILE,
            )
            logger.info("Checkpoint saved → epoch %d  val_loss=%.4f", epoch, val_loss)
        else:
            no_improve_cnt += 1
            if no_improve_cnt >= config.EARLY_STOP_PATIENCE:
                print(
                    f"\n  ⏹️  Early stopping triggered — "
                    f"no improvement for {config.EARLY_STOP_PATIENCE} epochs."
                )
                logger.info("Early stopping at epoch %d.", epoch)
                break

        log_cuda_memory(f"epoch {epoch} end")

    # ── Cleanup ────────────────────────────────────────────────────────────────
    clear_cuda_cache()
    total_time = time.time() - train_start
    m, s = divmod(int(total_time), 60)
    print(f"\n  ✅ Training complete in {m}m {s}s  |  best val_loss={best_val_loss:.4f}\n")
    logger.info("Training finished in %.1fs. Best val_loss=%.4f", total_time, best_val_loss)

    return history
