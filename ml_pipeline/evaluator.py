"""
ml_pipeline/evaluator.py
─────────────────────────
Test-set evaluation for SentryRAM v4.0.

Reports
-------
* Accuracy
* Precision / Recall / F1 (macro-averaged and per-class)
* Confusion matrix
* Classification report (sklearn-style)
* Saves all metrics to JSON for later comparison
"""

import json
import logging
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from . import config
from .device import log_cuda_memory

logger = logging.getLogger(__name__)


# ── Internal ───────────────────────────────────────────────────────────────────

def _collect_predictions(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference over the full loader and return ground-truth,
    predicted class indices, and max softmax probabilities.
    """
    model.eval()
    all_labels = []
    all_preds  = []
    all_probs  = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            logits  = model(X_batch)
            probs   = torch.softmax(logits, dim=1)
            preds   = probs.argmax(dim=1)

            all_labels.extend(y_batch.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.max(dim=1).values.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def _pretty_confusion_matrix(cm: np.ndarray, class_names: list) -> str:
    """Return a compact text rendering of the confusion matrix."""
    lines = ["  Confusion Matrix (rows=true, cols=pred):"]
    # Header
    short = [n[:10] for n in class_names]
    lines.append("  " + "".join(f"{h:>12s}" for h in short))
    for i, row in enumerate(cm):
        row_str = "".join(f"{v:>12,}" for v in row)
        lines.append(f"  {short[i]:<12s}{row_str}")
    return "\n".join(lines)


# ── Public API ─────────────────────────────────────────────────────────────────

def evaluate(
    model:       nn.Module,
    test_loader: DataLoader,
    device:      torch.device,
    label_map:   Dict[str, int],
) -> Dict:
    """
    Evaluate *model* on *test_loader* and print/save metrics.

    Parameters
    ----------
    model       : trained IntrusionDetectionNet (best checkpoint loaded)
    test_loader : test-set DataLoader
    device      : compute device
    label_map   : {class_name: int_index}

    Returns
    -------
    metrics : dict with all computed metrics
    """
    log_cuda_memory("eval start")
    print("\n" + "═" * 70)
    print("📊 EVALUATING ON TEST SET …")
    print("═" * 70)

    # Collect predictions
    y_true, y_pred, y_conf = _collect_predictions(model, test_loader, device)

    # Inverse label map: int → name
    idx_to_name = {v: k for k, v in label_map.items()}
    class_names = [idx_to_name[i] for i in range(len(label_map))]

    # ── Core metrics ──────────────────────────────────────────────────────────
    accuracy   = accuracy_score(y_true, y_pred)
    precision  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall     = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm         = confusion_matrix(y_true, y_pred)
    # Labels present in this split (some rare classes may be absent in test set)
    present_labels = sorted(set(y_true) | set(y_pred))
    present_names  = [idx_to_name[i] for i in present_labels]

    report     = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0,
    )

    # ── Console output ────────────────────────────────────────────────────────
    print(f"\n  Accuracy  : {accuracy*100:>8.4f}%")
    print(f"  Precision : {precision*100:>8.4f}%  (macro)")
    print(f"  Recall    : {recall*100:>8.4f}%  (macro)")
    print(f"  F1-Score  : {f1_macro*100:>8.4f}%  (macro)")
    print(f"  F1-Score  : {f1_weighted*100:>8.4f}%  (weighted)")
    print()
    print("  Per-class Report:")
    for line in report.splitlines():
        print("    " + line)
    print()
    print(_pretty_confusion_matrix(cm, class_names))

    # ── Log confidence stats ──────────────────────────────────────────────────
    mean_conf = float(y_conf.mean())
    low_conf  = int((y_conf < config.CONFIDENCE_THRESHOLD).sum())
    print(
        f"\n  Avg confidence: {mean_conf:.4f}  |  "
        f"Low-confidence predictions (<{config.CONFIDENCE_THRESHOLD}): {low_conf:,}"
    )

    # ── Build metrics dict ────────────────────────────────────────────────────
    metrics = {
        "accuracy":     float(accuracy),
        "precision":    float(precision),
        "recall":       float(recall),
        "f1_macro":     float(f1_macro),
        "f1_weighted":  float(f1_weighted),
        "avg_confidence": mean_conf,
        "low_confidence_count": low_conf,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "class_names": class_names,
    }

    # ── Persist ───────────────────────────────────────────────────────────────
    import os
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    metrics_path = config.METADATA_FILE
    # Load existing metadata and update if it exists
    try:
        with open(metrics_path, "r") as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    existing["test_metrics"] = metrics
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    logger.info(
        "Test metrics — accuracy=%.4f precision=%.4f recall=%.4f f1_macro=%.4f",
        accuracy, precision, recall, f1_macro
    )
    print(f"\n  💾 Metrics saved → {metrics_path}")
    print("═" * 70 + "\n")

    log_cuda_memory("eval end")
    return metrics
