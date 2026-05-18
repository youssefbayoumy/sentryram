"""
ml_pipeline/config.py
─────────────────────
Centralized configuration for SentryRAM v4.0 ML pipeline.
All hyperparameters, paths, and constants live here so every module
stays consistent without hard-coded magic numbers.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE_DIR     = os.path.join(BASE_DIR, "archive")
MODEL_DIR       = os.path.join(BASE_DIR, "ml_models")
LOG_DIR         = os.path.join(BASE_DIR, "ml_logs")

# Saved artefact filenames
CHECKPOINT_FILE = os.path.join(MODEL_DIR, "sentryram_v4_checkpoint.pt")
METADATA_FILE   = os.path.join(MODEL_DIR, "training_metadata.json")
LABEL_MAP_FILE  = os.path.join(MODEL_DIR, "label_map.json")
SCALER_FILE     = os.path.join(MODEL_DIR, "feature_scaler.pkl")
LOG_FILE        = os.path.join(LOG_DIR,   "training.log")

# ── Dataset ────────────────────────────────────────────────────────────────────
# Column name used by CICIDS2017 CSVs for the target label
LABEL_COLUMN    = " Label"

# Sampling cap per file to prevent OOM when loading all 8 CSVs at once.
# Set to None to load every row (requires ~16 GB RAM).
SAMPLE_PER_FILE = 100_000  # rows

# Train / validation / test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Random seed for reproducibility
SEED = 42

# ── Model ──────────────────────────────────────────────────────────────────────
# Hidden layer sizes for the feed-forward classifier
HIDDEN_LAYERS  = [512, 256, 128]
DROPOUT_RATE   = 0.3

# ── Training ───────────────────────────────────────────────────────────────────
NUM_EPOCHS     = 30
BATCH_SIZE     = 4096       # Large batch; effective on GPU with pin_memory
LEARNING_RATE  = 5e-4       # Lower LR → smoother convergence, less val_loss oscillation
WEIGHT_DECAY   = 1e-4
LR_STEP_SIZE   = 8          # StepLR: decay every N epochs
LR_GAMMA       = 0.5        # StepLR: multiply LR by this factor

# Early-stopping: stop if val-loss doesn't improve for this many epochs
EARLY_STOP_PATIENCE = 8     # Increased: 5 was too aggressive (stopped at epoch 7)

# Mixed-precision training (AMP) – only meaningful when CUDA is available
USE_AMP        = True

# DataLoader workers (0 = main process only, safe cross-platform)
NUM_WORKERS    = 4
PIN_MEMORY     = True       # Only effective on CUDA; harmless on CPU

# ── Inference ──────────────────────────────────────────────────────────────────
# Confidence threshold below which a prediction is reported as "uncertain"
CONFIDENCE_THRESHOLD = 0.70
