#!/usr/bin/env python3
"""
train.py — SentryRAM v4.0 Training Script
==========================================
Orchestrates the full GPU-accelerated ML pipeline:

  1. Device detection (CUDA → CPU fallback)
  2. Dataset loading and preprocessing
  3. Model construction
  4. AMP training with early stopping
  5. Evaluation on test set
  6. Artifact saving (checkpoint, scaler, metadata)

Usage
-----
  python train.py                   # uses config defaults
  python train.py --epochs 30
  python train.py --batch-size 8192
  python train.py --sample None     # load ALL data (needs ~16 GB RAM)
  python train.py --no-amp          # disable mixed precision
"""

import argparse
import json
import logging
import os
import sys
import time

# Ensure the repo root is on the path when invoked directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_pipeline import config
from ml_pipeline.device import get_device, clear_cuda_cache
from ml_pipeline.data_loader import load_and_preprocess
from ml_pipeline.model import IntrusionDetectionNet
from ml_pipeline.trainer import train
from ml_pipeline.evaluator import evaluate
from ml_pipeline.model_io import save_metadata, load_checkpoint


# ── Logging Setup ──────────────────────────────────────────────────────────────

def _setup_logging():
    os.makedirs(config.LOG_DIR, exist_ok=True)
    handlers = [
        logging.FileHandler(config.LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    # Suppress noisy sub-library logs
    for noisy in ("PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ── CLI Arguments ──────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SentryRAM v4.0 — GPU-Accelerated Intrusion Detection Training"
    )
    p.add_argument("--epochs",      type=int,   default=config.NUM_EPOCHS,
                   help=f"Number of training epochs (default: {config.NUM_EPOCHS})")
    p.add_argument("--batch-size",  type=int,   default=config.BATCH_SIZE,
                   help=f"Batch size (default: {config.BATCH_SIZE})")
    p.add_argument("--lr",          type=float, default=config.LEARNING_RATE,
                   help=f"Learning rate (default: {config.LEARNING_RATE})")
    p.add_argument("--sample",      type=str,   default=str(config.SAMPLE_PER_FILE),
                   help=f"Rows per CSV ('None' = all, default: {config.SAMPLE_PER_FILE})")
    p.add_argument("--no-amp",      action="store_true",
                   help="Disable Automatic Mixed Precision (AMP)")
    p.add_argument("--skip-train",  action="store_true",
                   help="Skip training, load existing checkpoint and evaluate")
    return p.parse_args()


# ── Banner ─────────────────────────────────────────────────────────────────────

BANNER = r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   ███████╗███████╗███╗   ██╗████████╗██████╗ ██╗   ██╗██████╗  █████╗ ███╗  ║
║   ██╔════╝██╔════╝████╗  ██║╚══██╔══╝██╔══██╗╚██╗ ██╔╝██╔══██╗██╔══██╗████╗ ║
║   ███████╗█████╗  ██╔██╗ ██║   ██║   ██████╔╝ ╚████╔╝ ██████╔╝███████║██╔██╗║
║   ╚════██║██╔══╝  ██║╚██╗██║   ██║   ██╔══██╗  ╚██╔╝  ██╔══██╗██╔══██║██║╚██║
║   ███████║███████╗██║ ╚████║   ██║   ██║  ██║   ██║   ██║  ██║██║  ██║██║ ╚█║
║   ╚══════╝╚══════╝╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚║
║                                                                              ║
║          Version 4.0 · GPU-Accelerated ML Pipeline · CICIDS2017             ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    _setup_logging()
    logger = logging.getLogger("train")
    args   = _parse_args()

    # Apply CLI overrides to config
    config.NUM_EPOCHS   = args.epochs
    config.BATCH_SIZE   = args.batch_size
    config.LEARNING_RATE = args.lr
    config.USE_AMP      = not args.no_amp
    config.SAMPLE_PER_FILE = (
        None if args.sample.lower() == "none" else int(args.sample)
    )

    print(BANNER)

    # 1. Device
    print("🔍 Detecting compute device …")
    device = get_device()

    if args.skip_train:
        # ── Evaluation-only mode ──────────────────────────────────────────────
        print("\n⏭️  --skip-train: loading checkpoint for evaluation …")
        _, val_loader, test_loader, _, label_map, _ = load_and_preprocess()
        model = load_checkpoint(device)
        evaluate(model, test_loader, device, label_map)
        return

    try:
        # 2. Data
        t0 = time.time()
        train_loader, val_loader, test_loader, scaler, label_map, num_features = (
            load_and_preprocess(config.SAMPLE_PER_FILE)
        )
        data_time = time.time() - t0
        logger.info("Data loading took %.1fs", data_time)

        # 3. Model
        num_classes = len(label_map)
        print(f"\n🏗️  Building model …")
        model = IntrusionDetectionNet(
            num_features=num_features,
            num_classes=num_classes,
        ).to(device)

        # 4. Train
        t1 = time.time()
        history = train(model, train_loader, val_loader, device, label_map)
        training_time = time.time() - t1

        # 5. Save metadata
        save_metadata(label_map, history, num_features, training_time)

        # 6. Load best checkpoint for evaluation
        print("\n📦 Loading best checkpoint for final evaluation …")
        best_model = load_checkpoint(device)

        # 7. Evaluate
        metrics = evaluate(best_model, test_loader, device, label_map)

        # 8. Update metadata with test metrics
        meta_path = config.METADATA_FILE
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            meta["test_metrics"] = metrics
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass

        print("✅ Training pipeline complete.")
        print(f"   Model checkpoint : {config.CHECKPOINT_FILE}")
        print(f"   Scaler           : {config.SCALER_FILE}")
        print(f"   Label map        : {config.LABEL_MAP_FILE}")
        print(f"   Metadata         : {config.METADATA_FILE}")
        print(f"   Training log     : {config.LOG_FILE}\n")

    except MemoryError:
        logger.exception("Out of memory — try reducing --sample or --batch-size")
        sys.exit(1)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            logger.error(
                "CUDA OOM — reduce --batch-size (current: %d) and retry.",
                config.BATCH_SIZE
            )
            clear_cuda_cache()
        else:
            logger.exception("Unexpected runtime error")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user.")
        sys.exit(0)
    except Exception:
        logger.exception("Fatal error during training")
        sys.exit(1)


if __name__ == "__main__":
    main()
