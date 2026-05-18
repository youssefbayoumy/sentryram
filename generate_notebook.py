"""
generate_pipeline_notebook.py
Generates SentryRAM_v4_Pipeline.ipynb  — the full ML notebook:
  1. Setup
  2. Data Loading & Preprocessing  (with EDA visualisations)
  3. Model Architecture
  4. Training                       (live loss / accuracy curves)
  5. Evaluation                     (confusion matrix, classification report)
  6. Inference Demo
"""
import json, os, uuid

ROOT = os.path.abspath(os.path.dirname(__file__))

def _id():
    return str(uuid.uuid4())[:8]

def md(src, cell_id=None):
    return {"cell_type": "markdown", "id": cell_id or _id(),
            "metadata": {}, "source": src}

def code(src, cell_id=None):
    return {"cell_type": "code", "id": cell_id or _id(),
            "execution_count": None, "metadata": {},
            "outputs": [], "source": src}

cells = []

# ══════════════════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
# 🛡️ SentryRAM v4.0 — ML Pipeline Notebook
### Preprocessing · Training · Evaluation · Inference

**Dataset:** CICIDS2017 (network intrusion detection, 15 attack classes)  
**Model:** IntrusionDetectionNet — Residual MLP with class-weighted CrossEntropy  
**Hardware:** Auto-detects CUDA; falls back to CPU gracefully

---
| Section | Contents |
|---|---|
| [1. Setup](#1-setup) | Imports, device selection, logging |
| [2. Preprocessing](#2-preprocessing) | Load CSVs, clean, encode, EDA plots |
| [3. Model](#3-model) | Architecture summary, parameter count |
| [4. Training](#4-training) | Training loop, live loss/accuracy curves |
| [5. Evaluation](#5-evaluation) | Confusion matrix, classification report |
| [6. Inference Demo](#6-inference-demo) | Run predictions on sample rows |
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 1. SETUP
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 1. Setup"))

cells.append(code("""\
import os, sys, json, logging, warnings
warnings.filterwarnings("ignore")

# ── Project root ───────────────────────────────────────────────────────────────
ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "..") if os.path.basename(os.getcwd()) == "tests"
    else os.getcwd()
)
sys.path.insert(0, ROOT)

# ── Scientific stack ───────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import torch

# ── SentryRAM pipeline ────────────────────────────────────────────────────────
from ml_pipeline import config
from ml_pipeline.device import get_device, clear_cuda_cache
from ml_pipeline.model  import IntrusionDetectionNet

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,          # suppress verbose pipeline logs in notebook
    format="%(levelname)s %(name)s: %(message)s",
)

# ── Plot style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "text.color":       "#e6edf3",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "grid.color":       "#21262d",
    "axes.grid":        True,
    "font.family":      "DejaVu Sans",
    "figure.dpi":       120,
})
ACCENT  = "#58a6ff"
SUCCESS = "#3fb950"
WARN    = "#d29922"
DANGER  = "#f85149"
PALETTE = [ACCENT, SUCCESS, WARN, DANGER, "#bc8cff", "#ff7b72",
           "#ffa657", "#79c0ff", "#56d364", "#e3b341",
           "#f78166", "#d2a8ff", "#7ee787", "#ffa198", "#cae8ff"]

# ── Environment summary ────────────────────────────────────────────────────────
DEVICE = get_device()
print(f"  Project root : {ROOT}")
print(f"  PyTorch      : {torch.__version__}")
print(f"  NumPy        : {np.__version__}")
print(f"  Pandas       : {pd.__version__}")
print(f"  Device       : {DEVICE}  {'✅ GPU' if DEVICE.type == 'cuda' else '⚠️  CPU (no GPU)'}")
if DEVICE.type == "cuda":
    print(f"  GPU          : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM         : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 2. Preprocessing\n\
Loads all CSVs from `archive/`, cleans Inf/NaN values, encodes labels, \
scales features, stratified-splits into train/val/test, and wraps \
everything in GPU-optimised DataLoaders."))

cells.append(code("""\
from ml_pipeline.data_loader import load_and_preprocess, _discover_csv_files

# ── Quick peek at available files ─────────────────────────────────────────────
csv_files = _discover_csv_files()
print(f"Found {len(csv_files)} CSV file(s) in archive/:")
for f in csv_files:
    size_mb = os.path.getsize(f) / 1e6
    print(f"  {os.path.basename(f):<55s}  {size_mb:>7.1f} MB")
"""))

cells.append(code("""\
# ── Run the full preprocessing pipeline ───────────────────────────────────────
# sample_per_file controls memory usage.  Set to None to load every row.
train_loader, val_loader, test_loader, scaler, label_map, num_features = \\
    load_and_preprocess(sample_per_file=config.SAMPLE_PER_FILE)

# Reverse map: int → class name
idx_to_name = {v: k for k, v in label_map.items()}
class_names = [idx_to_name[i] for i in range(len(label_map))]
num_classes = len(label_map)

print(f"\\n  Features : {num_features}")
print(f"  Classes  : {num_classes}")
"""))

cells.append(md("### 2.1 Class Distribution"))

cells.append(code("""\
# ── Collect label counts from train_loader ────────────────────────────────────
counts = np.zeros(num_classes, dtype=np.int64)
for _, y_batch in train_loader:
    for c in range(num_classes):
        counts[c] += int((y_batch == c).sum())

order   = np.argsort(counts)[::-1]
names_s = [class_names[i] for i in order]
vals_s  = counts[order]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Class Distribution — Training Set", fontsize=14, color="#e6edf3", y=1.02)

# Bar chart
ax = axes[0]
bars = ax.barh(range(len(names_s)), vals_s, color=PALETTE[:len(names_s)])
ax.set_yticks(range(len(names_s)))
ax.set_yticklabels(names_s, fontsize=9)
ax.set_xlabel("Sample count")
ax.set_title("Sample counts per class")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
for bar, v in zip(bars, vals_s):
    ax.text(bar.get_width() + max(vals_s)*0.01, bar.get_y() + bar.get_height()/2,
            f"{v:,}", va="center", fontsize=8, color="#e6edf3")

# Pie chart (top-8 + "Other")
ax2 = axes[1]
top_n  = min(8, num_classes)
top_v  = vals_s[:top_n]
other  = vals_s[top_n:].sum()
pie_v  = list(top_v) + ([other] if other > 0 else [])
pie_l  = names_s[:top_n] + (["Other"] if other > 0 else [])
ax2.pie(pie_v, labels=pie_l, colors=PALETTE[:len(pie_v)],
        autopct="%1.1f%%", pctdistance=0.8,
        textprops={"color": "#e6edf3", "fontsize": 8},
        wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5})
ax2.set_title("Class proportion")

plt.tight_layout()
plt.show()
print(f"\\nClass imbalance ratio (max/min): {vals_s.max()/max(vals_s.min(),1):.0f}x")
"""))

cells.append(md("### 2.2 Feature Statistics"))

cells.append(code("""\
# Grab a single batch for quick feature-level EDA
X_sample, y_sample = next(iter(train_loader))
X_np = X_sample.numpy()

# Feature variance (sorted descending — top-20 most variable)
var  = X_np.var(axis=0)
top  = np.argsort(var)[::-1][:20]

fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(range(20), var[top], color=ACCENT, alpha=0.85)
ax.set_xticks(range(20))
ax.set_xticklabels([f"F{i}" for i in top], rotation=45, fontsize=8)
ax.set_title("Top-20 Features by Variance (post-scaling)")
ax.set_ylabel("Variance")
plt.tight_layout()
plt.show()

print(f"Feature matrix shape in one batch : {X_np.shape}")
print(f"Mean across all features           : {X_np.mean():.4f}  (≈0 after StandardScaler)")
print(f"Std  across all features           : {X_np.std():.4f}  (≈1 after StandardScaler)")
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 3. Model Architecture\n\
`IntrusionDetectionNet` is a **Residual MLP** — each block has a skip \
connection so gradients flow cleanly even with deep stacks."))

cells.append(code("""\
model = IntrusionDetectionNet(
    num_features  = num_features,
    num_classes   = num_classes,
    hidden_layers = config.HIDDEN_LAYERS,
    dropout       = config.DROPOUT_RATE,
).to(DEVICE)

# ── Parameter summary ─────────────────────────────────────────────────────────
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(model)
print()
print(f"  Input features  : {num_features}")
print(f"  Hidden layers   : {config.HIDDEN_LAYERS}")
print(f"  Output classes  : {num_classes}")
print(f"  Dropout rate    : {config.DROPOUT_RATE}")
print(f"  Total params    : {total_params:,}")
print(f"  Trainable params: {trainable_params:,}")
print(f"  Device          : {next(model.parameters()).device}")
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAINING
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 4. Training\n\
- **Optimizer:** AdamW + StepLR scheduler  \n\
- **Loss:** Class-weighted CrossEntropyLoss (handles 80% BENIGN imbalance)  \n\
- **AMP:** Automatic Mixed Precision (auto-enabled on CUDA)  \n\
- **Early stopping:** Stops if val_loss doesn't improve for `PATIENCE` epochs  \n\
- **Checkpoint:** Best model saved to `ml_models/sentryram_v4_checkpoint.pt`\n\n\
> ⏱️ On CPU this takes ~5-10 min per epoch. Reduce `config.NUM_EPOCHS` or \
`SAMPLE_PER_FILE` if you want a quick test run."))

cells.append(code("""\
# ── Optional: reduce epochs for a quick smoke-test ───────────────────────────
# Uncomment the next line to override config for a fast test run:
# config.NUM_EPOCHS = 3

from ml_pipeline.trainer import train as train_model

history = train_model(
    model        = model,
    train_loader = train_loader,
    val_loader   = val_loader,
    device       = DEVICE,
    label_map    = label_map,
)
"""))

cells.append(md("### 4.1 Training Curves"))

cells.append(code("""\
epochs_ran = range(1, len(history["train_loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Training History — SentryRAM v4.0", fontsize=14,
             color="#e6edf3", y=1.02)

# Loss
ax = axes[0]
ax.plot(epochs_ran, history["train_loss"], color=ACCENT,   lw=2, label="Train Loss")
ax.plot(epochs_ran, history["val_loss"],   color=DANGER,   lw=2, label="Val Loss",   linestyle="--")
ax.set_xlabel("Epoch")
ax.set_ylabel("Cross-Entropy Loss")
ax.set_title("Loss")
ax.legend(facecolor="#161b22", edgecolor="#30363d")
best_ep = int(np.argmin(history["val_loss"])) + 1
ax.axvline(best_ep, color=SUCCESS, linestyle=":", lw=1.5, label=f"Best (epoch {best_ep})")
ax.legend(facecolor="#161b22", edgecolor="#30363d")

# Accuracy
ax2 = axes[1]
train_acc_pct = [a * 100 for a in history["train_acc"]]
val_acc_pct   = [a * 100 for a in history["val_acc"]]
ax2.plot(epochs_ran, train_acc_pct, color=ACCENT, lw=2, label="Train Acc")
ax2.plot(epochs_ran, val_acc_pct,   color=SUCCESS, lw=2, label="Val Acc",   linestyle="--")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Accuracy")
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax2.legend(facecolor="#161b22", edgecolor="#30363d")

plt.tight_layout()
plt.show()

best_val_loss = min(history["val_loss"])
best_val_acc  = max(history["val_acc"])
print(f"  Best val_loss : {best_val_loss:.4f}  (epoch {int(np.argmin(history['val_loss']))+1})")
print(f"  Best val_acc  : {best_val_acc*100:.2f}%  (epoch {int(np.argmax(history['val_acc']))+1})")
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 5. Evaluation\nLoads the **best checkpoint** and runs it against the held-out test set."))

cells.append(code("""\
from ml_pipeline.model_io import load_checkpoint
from ml_pipeline.evaluator import evaluate

# ── Load best checkpoint ──────────────────────────────────────────────────────
print(f"Loading checkpoint: {config.CHECKPOINT_FILE}")
model_eval = load_checkpoint(device=DEVICE)

# ── Run evaluation ────────────────────────────────────────────────────────────
metrics = evaluate(model_eval, test_loader, DEVICE, label_map)
"""))

cells.append(md("### 5.1 Confusion Matrix Heatmap"))

cells.append(code("""\
import itertools

cm = np.array(metrics["confusion_matrix"])

# Normalise rows → recall per class
with np.errstate(divide="ignore", invalid="ignore"):
    cm_norm = np.where(cm.sum(axis=1, keepdims=True) > 0,
                       cm / cm.sum(axis=1, keepdims=True), 0)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle("Confusion Matrix — Test Set", fontsize=14,
             color="#e6edf3", y=1.01)

for ax, data, title, fmt in zip(
    axes,
    [cm, cm_norm],
    ["Absolute counts", "Row-normalised (recall per class)"],
    [",d", ".2f"],
):
    sns.heatmap(
        data,
        annot=True, fmt=fmt,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        ax=ax,
        linewidths=0.5,
        linecolor="#0d1117",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 7},
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)

plt.tight_layout()
plt.show()
"""))

cells.append(md("### 5.2 Per-Class Metrics"))

cells.append(code("""\
from sklearn.metrics import precision_recall_fscore_support

# Re-collect predictions for per-class breakdown
model_eval.eval()
all_true, all_pred = [], []
with torch.no_grad():
    for X_b, y_b in test_loader:
        logits = model_eval(X_b.to(DEVICE))
        all_pred.extend(logits.argmax(1).cpu().numpy())
        all_true.extend(y_b.numpy())

y_true = np.array(all_true)
y_pred = np.array(all_pred)

prec, rec, f1, sup = precision_recall_fscore_support(
    y_true, y_pred, labels=range(num_classes), zero_division=0
)

df_metrics = pd.DataFrame({
    "Class":     class_names,
    "Precision": prec * 100,
    "Recall":    rec  * 100,
    "F1":        f1   * 100,
    "Support":   sup,
}).sort_values("F1", ascending=False)

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(df_metrics))
w = 0.25
ax.bar(x - w, df_metrics["Precision"], w, label="Precision", color=ACCENT,   alpha=0.9)
ax.bar(x,     df_metrics["Recall"],    w, label="Recall",    color=SUCCESS,  alpha=0.9)
ax.bar(x + w, df_metrics["F1"],        w, label="F1-Score",  color=WARN,     alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(df_metrics["Class"], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)
ax.set_title("Precision / Recall / F1 per Class (sorted by F1 desc)")
ax.legend(facecolor="#161b22", edgecolor="#30363d")
plt.tight_layout()
plt.show()

print("\\nPer-class breakdown:")
print(df_metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
"""))

# ══════════════════════════════════════════════════════════════════════════════
# 6. INFERENCE DEMO
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("---\n## 6. Inference Demo\n\
Demonstrates the `NetworkIntrusionPredictor` production wrapper — \
the same interface used by `sentry_ram.py` at runtime."))

cells.append(code("""\
from ml_pipeline.inference import NetworkIntrusionPredictor

predictor = NetworkIntrusionPredictor(device=DEVICE)
print(f"Predictor loaded  ✅  (threshold={config.CONFIDENCE_THRESHOLD})")
"""))

cells.append(code("""\
# ── Run predictions on 10 real test samples ───────────────────────────────────
X_demo, y_demo = next(iter(test_loader))
X_demo_np = X_demo[:10].numpy()

labels, confs = predictor.predict_batch_numpy(X_demo_np)
true_names    = [idx_to_name[int(y)] for y in y_demo[:10].numpy()]

print(f"{'#':<4} {'True Label':<35} {'Predicted':<35} {'Conf':>6}  {'Match'}")
print("─" * 90)
for i, (true, pred, conf) in enumerate(zip(true_names, labels, confs)):
    match = "✅" if true == pred else "❌"
    low   = "⚠️" if conf < config.CONFIDENCE_THRESHOLD else ""
    print(f"{i:<4} {true:<35} {pred:<35} {conf:>6.3f}  {match} {low}")
"""))

cells.append(code("""\
# ── Predict a single feature dict (as sentry_ram.py would call it) ───────────
import pickle

# Load the scaler to get feature names
with open(config.SCALER_FILE, "rb") as f:
    _scaler = pickle.load(f)

# Build a dummy feature dict (all zeros → likely classified as BENIGN)
feature_dict = {f"feature_{i}": 0.0 for i in range(num_features)}
result = predictor.predict(feature_dict)

print("Single-sample predict() result:")
print(f"  Label      : {result['label']}")
print(f"  Confidence : {result['confidence']:.4f}")
print(f"  Is attack  : {result['is_attack']}")
print(f"  Uncertain  : {result['uncertain']}")
"""))

cells.append(code("""\
# ── Confidence distribution over the full test set ────────────────────────────
all_confs = []
model_eval.eval()
with torch.no_grad():
    for X_b, _ in test_loader:
        probs = torch.softmax(model_eval(X_b.to(DEVICE)), dim=1)
        all_confs.extend(probs.max(dim=1).values.cpu().numpy())

all_confs = np.array(all_confs)

fig, ax = plt.subplots(figsize=(12, 4))
ax.hist(all_confs, bins=80, color=ACCENT, alpha=0.85, edgecolor="#0d1117")
ax.axvline(config.CONFIDENCE_THRESHOLD, color=DANGER, lw=2, linestyle="--",
           label=f"Threshold = {config.CONFIDENCE_THRESHOLD}")
ax.set_xlabel("Max softmax confidence")
ax.set_ylabel("Sample count")
ax.set_title("Prediction Confidence Distribution — Test Set")
ax.legend(facecolor="#161b22", edgecolor="#30363d")
plt.tight_layout()
plt.show()

low_conf_pct = (all_confs < config.CONFIDENCE_THRESHOLD).mean() * 100
print(f"  Mean confidence          : {all_confs.mean():.4f}")
print(f"  Median confidence        : {np.median(all_confs):.4f}")
print(f"  Low-confidence (<{config.CONFIDENCE_THRESHOLD}) : {low_conf_pct:.2f}% of test samples")
"""))

# ── Assemble notebook ──────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13.0"},
    },
    "cells": cells,
}

out = os.path.join(ROOT, "SentryRAM_v4_Pipeline.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

print(f"✅  Notebook written → {out}")
print(f"   Cells: {len(cells)}  "
      f"(md={sum(1 for c in cells if c['cell_type']=='markdown')}, "
      f"code={sum(1 for c in cells if c['cell_type']=='code')})")
