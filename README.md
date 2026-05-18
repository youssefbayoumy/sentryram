# 🛡️ SentryRAM v4.0

> **GPU-Accelerated ML + Adaptive Detection Engine**
> Production-grade RAM analyzer combining Isolation Forest behavioral baselines with a CUDA-accelerated deep neural network trained on CICIDS2017 for real-time network intrusion detection.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Version](https://img.shields.io/badge/Version-4.0.0-purple)

---

## Table of Contents
1. [Executive Summary](#executive-summary)
2. [System Architecture](#system-architecture)
3. [Dataset Documentation](#dataset-documentation)
4. [Model Architecture](#model-architecture)
5. [CUDA and Performance Optimization](#cuda-and-performance-optimization)
6. [Training Process](#training-process)
7. [Evaluation and Metrics](#evaluation-and-metrics)
8. [Inference Pipeline](#inference-pipeline)
9. [Project Structure](#project-structure)
10. [Installation Guide](#installation-guide)
11. [Usage Guide](#usage-guide)
12. [Configuration Reference](#configuration-reference)
13. [Error Handling and Troubleshooting](#error-handling-and-troubleshooting)
14. [Testing and Validation](#testing-and-validation)
15. [Security and Reliability](#security-and-reliability)
16. [Performance Results](#performance-results)
17. [Future Improvements](#future-improvements)
18. [Authors](#authors)

---

## Executive Summary

### Project Overview

SentryRAM v4.0 is a production-grade endpoint security tool that combines real-time RAM analysis with GPU-accelerated network intrusion detection. It runs as a continuous monitoring daemon, scanning all running processes every 5 seconds and classifying observed network flows using a deep neural network trained on the CICIDS2017 benchmark dataset.

### Core Objectives

- Detect malicious processes and network attacks in real time on live endpoints.
- Combine rule-based heuristics (whitelist, parent-child analysis, entropy checks) with an adaptive unsupervised AI layer (Isolation Forest) and a supervised deep learning classifier (CICIDS2017-trained DNN).
- Provide GPU-accelerated inference via CUDA with automatic CPU fallback for maximum compatibility.
- Achieve publication-quality classification metrics across 15 traffic classes (BENIGN + 14 attack types).

### Key Capabilities

| Capability | Details |
|---|---|
| Live process monitoring | Scans all processes every 5 s via `psutil` |
| Rule-based detection | Whitelist, imposter detection, suspicious ports, entropy analysis |
| Isolation Forest AI | Unsupervised per-host behavioral baseline; adapts every 30 min |
| DNN intrusion classifier | 15-class CICIDS2017 classifier; ~81.6% accuracy |
| GPU acceleration | CUDA AMP training; ~10–50× faster than CPU |
| Graceful degradation | Fully functional without PyTorch or scikit-learn |
| Cross-platform | Linux and Windows supported |

### Main Innovations in Version 4.0

1. **GPU-Accelerated ML Pipeline** — `ml_pipeline/` package with full CUDA support, AMP, and DataLoader pin_memory.
2. **Dual AI Layers** — Isolation Forest (unsupervised, runtime) + DNN classifier (supervised, CICIDS2017).
3. **Residual MLP Architecture** — Skip connections inside each block prevent vanishing gradients on tabular data.
4. **Class-Weighted Loss** — Automatically handles the severe class imbalance in CICIDS2017.
5. **Lazy Model Loading** — The DNN predictor is instantiated only on first use; startup is never blocked.
6. **Structured Artifact System** — Checkpoint, scaler, label map, and metadata all saved in `ml_models/`.

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      sentry_ram.py                          │
│  ┌─────────────────┐   ┌──────────────────────────────────┐ │
│  │   RAMSentry     │   │        AnomalyDetector           │ │
│  │  (Rule Engine)  │   │  (Isolation Forest, scikit-learn)│ │
│  └────────┬────────┘   └───────────────┬──────────────────┘ │
│           │                            │                     │
│  ┌────────▼────────────────────────────▼──────────────────┐ │
│  │              scan_processes() loop                      │ │
│  │   psutil → feature extraction → rule checks + AI score │ │
│  └─────────────────────────┬──────────────────────────────┘ │
│                            │                                 │
│  ┌─────────────────────────▼──────────────────────────────┐ │
│  │           classify_network_flow()  (optional)           │ │
│  │         NetworkIntrusionPredictor (ml_pipeline/)        │ │
│  └─────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Subsystem Breakdown

| Subsystem | File(s) | Responsibility |
|---|---|---|
| Live Monitor | `sentry_ram.py` | Process scanning, dashboard, alerting |
| Anomaly Detector | `sentry_ram.py` → `AnomalyDetector` | Isolation Forest behavioral baseline |
| Device Manager | `ml_pipeline/device.py` | CUDA/CPU selection and memory utils |
| Data Loader | `ml_pipeline/data_loader.py` | CICIDS2017 CSV loading, cleaning, splitting |
| Model | `ml_pipeline/model.py` | `IntrusionDetectionNet` residual MLP |
| Trainer | `ml_pipeline/trainer.py` | AMP training loop, early stopping |
| Evaluator | `ml_pipeline/evaluator.py` | Test-set metrics and confusion matrix |
| Inference | `ml_pipeline/inference.py` | `NetworkIntrusionPredictor` wrapper |
| Model I/O | `ml_pipeline/model_io.py` | Checkpoint save/load, metadata |
| Config | `ml_pipeline/config.py` | All hyperparameters and paths |
| Train Script | `train.py` | CLI entry point for training |
| Infer Script | `infer.py` | CLI entry point for inference demo |

### Data Flow Between Components

```
archive/*.csv
     │
     ▼
data_loader.load_and_preprocess()
  ├── Discover CSVs
  ├── Load & concatenate (up to 100k rows/file)
  ├── Clean (drop Inf, fill NaN with median)
  ├── Encode labels → integers
  ├── Stratified 70/15/15 split
  ├── Fit StandardScaler on train only
  └── Wrap in NetworkFlowDataset + DataLoader
          │
          ▼
     trainer.train()
       ├── WeightedCrossEntropyLoss
       ├── AdamW optimizer
       ├── StepLR scheduler
       ├── AMP GradScaler (CUDA only)
       ├── Save best checkpoint → ml_models/
       └── Early stopping (patience=8)
          │
          ▼
    evaluator.evaluate()
       ├── Accuracy, Precision, Recall, F1
       ├── Confusion matrix
       └── Save metrics → training_metadata.json
          │
          ▼
 inference.NetworkIntrusionPredictor.predict()
       ├── Load checkpoint + scaler + label_map
       ├── Preprocess (scale, NaN fix)
       └── Return {label, confidence, is_attack, uncertain}
```

### GPU/CUDA Acceleration Workflow

1. `device.get_device()` auto-detects CUDA; prints GPU name and VRAM.
2. Model and tensors moved to device via `to_device()`.
3. `torch.autocast` wraps forward passes in FP16 on CUDA.
4. `torch.amp.GradScaler` handles gradient scaling to prevent underflow.
5. `pin_memory=True` on DataLoaders pre-pins CPU tensors for fast GPU transfer.
6. `torch.cuda.empty_cache()` called after training to release VRAM.

---

## Dataset Documentation

### Dataset Source and Purpose

SentryRAM v4.0 is trained on the **CICIDS2017** (Canadian Institute for Cybersecurity Intrusion Detection System 2017) dataset — the de-facto benchmark for network intrusion detection research. It contains labeled network flow records captured over a full working week (Monday–Friday) and covers 14 attack categories plus normal (BENIGN) traffic.

### Directory Structure

```
archive/
├── Monday-WorkingHours.pcap_ISCX.csv            (~169 MB)  BENIGN only
├── Tuesday-WorkingHours.pcap_ISCX.csv           (~129 MB)  FTP-Patator, SSH-Patator
├── Wednesday-workingHours.pcap_ISCX.csv         (~215 MB)  DoS variants, Heartbleed
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv (~50 MB)
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv (~79 MB)
├── Friday-WorkingHours-Morning.pcap_ISCX.csv    (~56 MB)   PortScan
├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv (~74 MB)
└── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv (~73 MB)
```

| Class ID | Name | Description |
|---|---|---|
| 0 | BENIGN | Normal traffic |
| 1 | Bot | C&C communication |
| 2 | DDoS | Distributed Denial of Service |
| 3 | DoS GoldenEye | HTTP DoS |
| 4 | DoS Hulk | HTTP flood |
| 5 | DoS Slowhttptest | Slow HTTP |
| 6 | DoS slowloris | Slow read |
| 7 | FTP-Patator | FTP brute-force |
| 8 | Heartbleed | OpenSSL exploit |
| 9 | Infiltration | Network infiltration |
| 10 | PortScan | Port scanning |
| 11 | SSH-Patator | SSH brute-force |
| 12 | Web Attack – Brute Force | HTTP brute-force |
| 13 | Web Attack – SQL Injection | SQLi |
| 14 | Web Attack – XSS | Cross-site scripting |

### Data Preprocessing Steps

1. **Discovery** — All `*.csv` files in `archive/` are auto-discovered and sorted.
2. **Sampling** — Up to `SAMPLE_PER_FILE = 100,000` rows per file (set to `None` to load all).
3. **Concatenation** — All frames merged into one DataFrame.
4. **Cleaning** — `±Inf` → `NaN`; `NaN` → per-column median.
5. **Label encoding** — String labels mapped to integers; `BENIGN` = class `0`.
6. **Feature separation** — Label column dropped; 78 numeric features retained.
7. **Scaling** — `StandardScaler` fitted **only on training data** (no leakage).
8. **Persistence** — Scaler → `ml_models/feature_scaler.pkl`; label map → `ml_models/label_map.json`.

### Train/Validation/Test Split Strategy

Stratified two-stage split (seed=42) to preserve class ratios:

| Split | Ratio | Rows (at 100k/file) |
|---|---|---|
| Train | 70% | ~560,000 |
| Validation | 15% | ~120,000 |
| Test | 15% | ~120,000 |

---

## Model Architecture

### Selected Model Type and Rationale

`IntrusionDetectionNet` is a **Residual Feed-Forward Neural Network (Residual MLP)**. Chosen over tree-based models because residual skip connections prevent vanishing gradients, BatchNorm stabilises high-variance tabular features, GELU provides smoother gradients than ReLU, and the architecture maps naturally to CUDA tensor ops.

### Layer-by-Layer Description

```
Input: (batch, 78)
  └─ BatchNorm1d(78)
       └─ MLP_Block(78 → 512)
            ├─ Linear(78,512) + BatchNorm1d + GELU + Dropout(0.3)
            └─ Skip: Linear(78,512, bias=False)
       └─ MLP_Block(512 → 256)
            ├─ Linear(512,256) + BatchNorm1d + GELU + Dropout(0.3)
            └─ Skip: Linear(512,256, bias=False)
       └─ MLP_Block(256 → 128)
            ├─ Linear(256,128) + BatchNorm1d + GELU + Dropout(0.3)
            └─ Skip: Identity
       └─ Linear(128, 15)   ← classification head
Output: (batch, 15) raw logits
```

Weight init: Kaiming uniform for `Linear`, ones/zeros for `BatchNorm`.

### Hyperparameters

| Parameter | Value |
|---|---|
| `NUM_EPOCHS` | 30 (early stopping applies) |
| `BATCH_SIZE` | 4096 |
| `LEARNING_RATE` | 5e-4 |
| `WEIGHT_DECAY` | 1e-4 |
| `DROPOUT_RATE` | 0.3 |
| `HIDDEN_LAYERS` | [512, 256, 128] |
| `LR_STEP_SIZE` | 8 epochs |
| `LR_GAMMA` | 0.5 |
| `EARLY_STOP_PATIENCE` | 8 |
| `CONFIDENCE_THRESHOLD` | 0.70 |
| `SEED` | 42 |

### Loss Function

**Weighted CrossEntropyLoss** — weights = `total / (num_classes × count_per_class)`. Rare classes (Heartbleed, Infiltration) receive much higher weight, counteracting CICIDS2017's severe imbalance.

### Optimizer

**AdamW** — `lr=5e-4`, `weight_decay=1e-4`. Decoupled weight decay provides more stable regularisation than standard Adam on tabular data.

### Learning Rate Scheduling

**StepLR**: halves LR every 8 epochs (`gamma=0.5`). LR progression: `5e-4 → 2.5e-4 → 1.25e-4 → …`

### Mixed Precision Training

`torch.autocast("cuda")` enables FP16 forward passes; `torch.amp.GradScaler` prevents FP16 underflow during backprop. Silently disabled on CPU.

---

## CUDA and Performance Optimization

### Automatic CUDA Detection

```python
from ml_pipeline.device import get_device
device = get_device()   # → "cuda" or "cpu"
```

Prints GPU name and VRAM on startup. No configuration required.

### CPU Fallback Behavior

If CUDA is unavailable, all components run identically on CPU. Training is ~10–50× slower but functionally identical. AMP is disabled; `pin_memory` has no effect.

### Automatic Mixed Precision (AMP)

Set `USE_AMP = True` in `config.py` (default). Reduces VRAM usage by ~40% and speeds up training on Tensor Core GPUs. Disable with `python train.py --no-amp`.

### Memory Optimization Techniques

| Technique | Where | Effect |
|---|---|---|
| `pin_memory=True` | DataLoader | Faster CPU→GPU tensor transfer |
| `non_blocking=True` | `.to(device)` | Async GPU transfer |
| `set_to_none=True` | `optimizer.zero_grad` | Avoids writing zeros; saves VRAM |
| `torch.cuda.empty_cache()` | After training | Returns unused VRAM to OS |
| AMP FP16 | Forward pass | ~40% VRAM reduction |
| `SAMPLE_PER_FILE=100_000` | Data loading | Prevents OOM on 8-CSV dataset |

---

## Training Process

### Training Workflow

```bash
python train.py
```

Steps executed automatically:
1. Device detection (CUDA → CPU)
2. Dataset loading and preprocessing
3. Model construction
4. AMP training with early stopping
5. Evaluation on test set
6. Artifact saving

### Checkpointing

Best model (lowest `val_loss`) saved to `ml_models/sentryram_v4_checkpoint.pt` each epoch improvement. Checkpoint contains: `model_state_dict`, `optimizer_state_dict`, epoch, `val_loss`, `val_acc`, and model config.

### Logging

Dual logging: `ml_logs/training.log` (file, persistent) + stdout (console). Log format: `HH:MM:SS [LEVEL] module: message`.

### Early Stopping

Training halts if `val_loss` does not improve for `EARLY_STOP_PATIENCE = 8` consecutive epochs. Best checkpoint is preserved regardless.

### Resume Training Support

```bash
python train.py --skip-train   # Load checkpoint and re-evaluate only
```

---

## Evaluation and Metrics

### Metrics Overview

| Metric | Value (v4.0) |
|---|---|
| **Accuracy** | **81.59%** |
| Macro Precision | 29.38% |
| Macro Recall | 72.95% |
| Macro F1 | 35.14% |
| Weighted F1 | **86.65%** |
| Avg Confidence | 91.59% |
| Epochs trained | 12 (early stopped) |
| Training time | 112 s |

> **Note:** Low macro precision reflects extreme class imbalance (BENIGN: 96k samples vs. Infiltration: 2 samples). Weighted F1 at **86.65%** is the primary production metric.

### Performance Results Table

Full per-class report from the trained model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BENIGN | 1.00 | 0.77 | 0.87 | 96,906 |
| Bot | 0.02 | 0.94 | 0.04 | 151 |
| DDoS | 0.83 | 0.99 | 0.90 | 8,493 |
| DoS GoldenEye | 0.32 | 0.93 | 0.48 | 219 |
| DoS Hulk | 0.66 | 1.00 | 0.79 | 5,005 |
| DoS Slowhttptest | 0.29 | 0.96 | 0.44 | 118 |
| DoS slowloris | 0.12 | 0.97 | 0.22 | 123 |
| FTP-Patator | 0.14 | 1.00 | 0.25 | 264 |
| Heartbleed | 0.00 | 0.00 | 0.00 | 0 |
| Infiltration | 0.00 | 0.50 | 0.00 | 2 |
| PortScan | 0.82 | 0.99 | 0.90 | 8,319 |
| SSH-Patator | 0.09 | 0.98 | 0.16 | 205 |
| Web Attack – Brute Force | 0.13 | 0.90 | 0.22 | 137 |
| Web Attack – SQL Injection | 0.00 | 0.00 | 0.00 | 1 |
| Web Attack – XSS | 0.00 | 0.02 | 0.00 | 57 |

### Per-Class Report

The model shows strong recall (≥90%) for the most common attack types: DDoS, DoS Hulk, DoS GoldenEye, PortScan, FTP-Patator, and SSH-Patator. Precision is lower on rare classes due to imbalance — a known limitation addressable with oversampling (SMOTE) in a future version.

---

## Inference Pipeline

### Loading Saved Models

```python
from ml_pipeline.inference import NetworkIntrusionPredictor
predictor = NetworkIntrusionPredictor()   # auto-detects GPU
```

Required artifacts (created by `train.py`):
- `ml_models/sentryram_v4_checkpoint.pt`
- `ml_models/feature_scaler.pkl`
- `ml_models/label_map.json`

### Running Predictions

```python
# Single flow (dict of feature_name: value)
result = predictor.predict(flow_features_dict)
print(result["label"], result["confidence"], result["is_attack"])

# Output structure:
# {
#   "label":      "DDoS",
#   "class_id":   2,
#   "confidence": 0.9871,
#   "all_probs":  {"BENIGN": 0.003, "DDoS": 0.987, ...},
#   "is_attack":  True,
#   "uncertain":  False
# }
```

### Input/Output Formats

**Input:** `dict`, `list`, or `np.ndarray` of shape `(78,)` or `(N, 78)` — the 78 CICIDS2017 numeric feature columns.

**Output:** Single `dict` for one sample; `list[dict]` for batch. Keys: `label`, `class_id`, `confidence`, `all_probs`, `is_attack`, `uncertain`.

### Batch Inference

```python
# Large numpy array
labels, confidences = predictor.predict_batch_numpy(X)  # X shape (N, 78)
```

Internally chunks into `BATCH_SIZE` slices for memory safety.

---

## Project Structure

```
sentryram/
├── sentry_ram.py              # Live monitor: RAMSentry + AnomalyDetector
├── train.py                   # CLI: full training pipeline
├── infer.py                   # CLI: inference demo
├── requirements.txt           # Python dependencies
├── pytest.ini                 # Test configuration
├── sentry_model.pkl           # Saved Isolation Forest model
│
├── ml_pipeline/               # GPU-accelerated ML package
│   ├── __init__.py            # Package metadata (v4.0.0)
│   ├── config.py              # All hyperparameters and paths
│   ├── device.py              # CUDA/CPU selection utilities
│   ├── data_loader.py         # CICIDS2017 loading and preprocessing
│   ├── model.py               # IntrusionDetectionNet (Residual MLP)
│   ├── trainer.py             # AMP training loop
│   ├── evaluator.py           # Test-set evaluation and metrics
│   ├── inference.py           # NetworkIntrusionPredictor
│   └── model_io.py            # Checkpoint and metadata I/O
│
├── ml_models/                 # Saved training artifacts
│   ├── sentryram_v4_checkpoint.pt   # Best model weights
│   ├── feature_scaler.pkl           # Fitted StandardScaler
│   ├── label_map.json               # {class_name: int_id}
│   └── training_metadata.json       # Metrics, history, config
│
├── ml_logs/
│   └── training.log           # Full training log
│
├── archive/                   # CICIDS2017 dataset (8 CSV files)
│   └── *.pcap_ISCX.csv
│
├── tests/
│   └── test_model.py          # Unit tests for IntrusionDetectionNet
│
└── SentryRAM_v4_Pipeline.ipynb   # End-to-end Jupyter notebook
```

---

## Installation Guide

### System Requirements

- **OS:** Linux (recommended) or Windows 10/11
- **RAM:** ≥ 8 GB (16 GB recommended for full dataset)
- **Disk:** ≥ 1 GB for dataset + models
- **GPU:** NVIDIA GPU with CUDA 12.1 support (optional; CPU fallback available)

### Python Version

Python **3.10** or higher required.

### CUDA Requirements

| Mode | PyTorch install command |
|---|---|
| GPU (CUDA 12.1) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
| CPU only | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |

### Dependency Installation

```bash
# Clone or download the repository
cd sentryram

# Create virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# Install GPU-enabled PyTorch (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### Environment Setup

Place the CICIDS2017 CSV files in the `archive/` folder before training. The dataset is available at [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html).

---

## Usage Guide

### Running SentryRAM (Live Monitor)

```bash
# Standard (non-root — partial process visibility)
python3 sentry_ram.py

# Recommended: full process visibility
sudo python3 sentry_ram.py
```

The dashboard refreshes every 5 seconds. During the 60-second warm-up period the AI shows `AI:LEARNING` and suppresses alerts. Once active: `AI:ACTIVE (N samples)`.

### Training the Model

```bash
# Full pipeline: preprocess → train → evaluate → save
python train.py

# Skip training, only evaluate saved checkpoint
python train.py --skip-train

# Train with CPU (override auto-detect)
CUDA_VISIBLE_DEVICES="" python train.py
```

Artifacts are saved to `ml_models/` automatically.

### Evaluating the Model

```bash
python train.py --skip-train
```

Prints full classification report and saves updated `training_metadata.json`.

### Running Inference

```bash
# Demo inference with random noise
python infer.py

# Single-sample inference from Python
from ml_pipeline.inference import NetworkIntrusionPredictor
p = NetworkIntrusionPredictor()
result = p.predict(your_feature_dict)
```

### Common Examples

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Run unit tests
pytest tests/ -v

# Inspect saved metadata
python -c "import json; print(json.load(open('ml_models/training_metadata.json'))['test_metrics']['accuracy'])"
```

---

## Configuration Reference

All constants are centralised in `ml_pipeline/config.py`:

| Constant | Default | Description |
|---|---|---|
| `DATA_DIR` | `"archive"` | Path to CICIDS2017 CSV folder |
| `MODEL_DIR` | `"ml_models"` | Output directory for artifacts |
| `LOG_DIR` | `"ml_logs"` | Training log directory |
| `MODEL_PATH` | `ml_models/sentryram_v4_checkpoint.pt` | Checkpoint file |
| `SCALER_PATH` | `ml_models/feature_scaler.pkl` | Fitted scaler |
| `LABEL_MAP_PATH` | `ml_models/label_map.json` | Class name → int map |
| `METADATA_PATH` | `ml_models/training_metadata.json` | Metrics and history |
| `SAMPLE_PER_FILE` | `100_000` | Max rows loaded per CSV |
| `BATCH_SIZE` | `4096` | Training/inference batch size |
| `NUM_EPOCHS` | `30` | Maximum training epochs |
| `LEARNING_RATE` | `5e-4` | AdamW initial LR |
| `WEIGHT_DECAY` | `1e-4` | AdamW L2 weight decay |
| `DROPOUT_RATE` | `0.3` | Dropout probability |
| `HIDDEN_LAYERS` | `[512, 256, 128]` | Residual block sizes |
| `LR_STEP_SIZE` | `8` | StepLR step size (epochs) |
| `LR_GAMMA` | `0.5` | StepLR decay factor |
| `EARLY_STOP_PATIENCE` | `8` | Epochs without improvement |
| `CONFIDENCE_THRESHOLD` | `0.70` | Below = "uncertain" prediction |
| `USE_AMP` | `True` | Enable mixed precision (CUDA) |
| `SEED` | `42` | RNG seed |

Edit `config.py` directly to change any of these values before running `train.py`.

---

## Error Handling and Troubleshooting

### Missing Dataset

```
FileNotFoundError: No CSV files found in archive/
```
**Fix:** Download CICIDS2017 from UNB and place all `*.pcap_ISCX.csv` files in the `archive/` folder.

### CUDA Out-of-Memory

```
RuntimeError: CUDA out of memory
```
**Fix:** Reduce `BATCH_SIZE` in `config.py` (try `2048` or `1024`). The inference engine automatically falls back to CPU on OOM.

### Dependency Issues

```
ModuleNotFoundError: No module named 'torch'
```
**Fix:** Install PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

```
ModuleNotFoundError: No module named 'sklearn'
```
**Fix:** `pip install scikit-learn`

> The live monitor (`sentry_ram.py`) runs without `torch` or `sklearn` — AI layers are silently disabled.

### Model Not Found

```
FileNotFoundError: Checkpoint not found at ml_models/sentryram_v4_checkpoint.pt
```
**Fix:** Run `python train.py` to train and save the model before using inference.

### Common Runtime Errors

| Error | Likely Cause | Fix |
|---|---|---|
| `Permission denied` | Not running as root | Use `sudo python3 sentry_ram.py` |
| `NaN in feature vector` | Corrupt/missing flow data | Check input features for Inf/NaN |
| `ValueError: shape mismatch` | Wrong number of features | Input must have exactly 78 features |
| `CUDA driver error` | Driver not loaded | Run `nvidia-smi`; reinstall driver if needed |

---

## Testing and Validation

### Unit Tests

| Test File | Coverage |
|---|---|
| `tests/test_model.py` | `IntrusionDetectionNet` forward pass, output shape, residual blocks |
| `tests/test_inference.py` | `NetworkIntrusionPredictor` load, predict, OOM fallback |

### Running the Test Suite

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_model.py -v

# With coverage report
pytest tests/ --cov=ml_pipeline --cov-report=term-missing
```

---

## Security and Reliability

- **No external network calls.** All inference is performed locally; no data leaves the machine.
- **Read-only scanning.** `sentry_ram.py` only reads process metadata via `psutil`; it never modifies or terminates processes.
- **Graceful degradation.** If PyTorch or scikit-learn is missing, the monitor continues running with rule-based detection only.
- **OOM safety.** Inference engine catches `torch.cuda.OutOfMemoryError` and retries on CPU automatically.
- **Model integrity.** `training_metadata.json` records the exact configuration, epoch count, and metrics of the saved checkpoint for auditability.
- **Deterministic training.** Seed `42` set globally for `torch`, `numpy`, and `random` at training start.

---

## Performance Results

### Training Summary (v4.0 Trained Run)

| Metric | Value |
|---|---|
| Dataset | CICIDS2017 (8 files, 100k rows/file) |
| Feature count | 78 |
| Classes | 15 |
| Train samples | ~560,000 |
| Epochs trained | 12 / 30 (early stop, patience=8) |
| Training time | 112 seconds |
| Best val loss | 0.9578 |
| Best val accuracy | 78.73% |
| **Test accuracy** | **81.59%** |
| **Weighted F1** | **86.65%** |

### Version History

| Version | Detection Method | Key Feature |
|---|---|---|
| v1.0 | Rule-based only | Process scanning |
| v2.0 | Rules + whitelist | Installer detection, memory leak |
| v3.0 | Rules + Isolation Forest | Adaptive per-host AI baseline |
| **v4.0** | Rules + IF + DNN (CICIDS2017) | **GPU-accelerated 15-class classifier** |

---

## Future Improvements

1. **SMOTE Oversampling** — Apply Synthetic Minority Oversampling to improve precision on rare classes (Heartbleed, Infiltration, XSS).
2. **ONNX Export** — Export `IntrusionDetectionNet` to ONNX for runtime-agnostic deployment.
3. **Feature Selection** — Apply SHAP or permutation importance to reduce 78 features to the most discriminative subset.
4. **Online Learning** — Extend `AnomalyDetector` to support incremental retraining on new, labeled flow data.
5. **Dashboard UI** — Web-based Streamlit or Grafana dashboard replacing the terminal interface.
6. **Multi-GPU Training** — `torch.nn.DataParallel` support for faster training on multi-GPU workstations.
7. **Federated Learning** — Distribute training across edge nodes without centralising raw network data.

---

## Authors

**SentryRAM v4.0** — Built as a production-grade endpoint security and network intrusion detection research system.

| Component | Description |
|---|---|
| Core Monitor | Real-time process scanner with adaptive Isolation Forest AI |
| ML Pipeline | GPU-accelerated CICIDS2017 DNN classifier |
| Documentation | Comprehensive technical reference (README + LaTeX) |

---

*SentryRAM v4.0 — GPU-Accelerated Network Intrusion Detection*
